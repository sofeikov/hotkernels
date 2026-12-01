// void searchsorted_f32(const float *a, const float *v, int64_t *out, size_t n,
//                       size_t needles);
//
// a holds n float32 values sorted ascending, NaN last; v holds `needles`
// values to search for. For each needle, out[j] = the first index i with
// !less(a[i], v[j]), where less(x, y) = x < y || (y is NaN && x is not NaN):
// np.searchsorted(a, v).
//
// The search is a branchless lower bound with power-of-two steps. Let p be
// the largest power of two <= n, and q, r the first probe and the first move:
// q = p and r = n - p, except that when n is a power of two the first step
// could only give 0, and the step h = p/2 takes its place (q = r = p/2).
// Each needle keeps an index `base`, with the answer always in
// [base, base + len] and base + len <= n:
//     first:  base = (a[q - 1] < key) ? r : 0           len = q
//     then for h = q/2, q/4, ..., 1:
//             if (a[base + h - 1] < key) base += h      len = h
//     last:   if (a[base] < key) base += 1
// ("<" stands for "moves right": a[i] < key on the left side, a[i] <= key on
// the right.) The steps depend only on n, so many searches run in step and
// their probes overlap.
//
// Needles are taken in blocks of up to 256, a multiple of four. Each step is
// one sweep over the block, four needles to a vector register: their bases
// are kept packed as 32-bit byte offsets in the block's own part of `out`,
// which has eight bytes per needle. A step for four needles loads their
// bases twice (into general registers for the addresses, and as a vector),
// loads the four probes one by one and puts them together with `ins`,
// compares them with the four keys, and adds h where the compare holds.
// Up to 131,072 elements, where a is in the cache and a probe is short, a
// sweep takes two steps: the second takes the new bases from the vector
// (`fmov`, `mov` and two `lsr`) instead of from memory. Beyond that the
// longer path from one step to the next leaves fewer misses in flight.
//
// The first sweep takes the first three steps without a gather: every
// needle's first probe is a[q - 1], its second one of two elements and its
// third one of four, all known before the sweep and chosen with the masks of
// the steps before (`bsl`). The last steps are a count: once a search's
// window is eight elements, they are loaded with one `ldp` and the answer is
// base plus the number below the key. Short arrays use fewer of these: three
// first steps from q = 16, two at q = 8, one below; the count over eight
// from q = 32, over four from q = 4 to q = 16, where the first sweep leaves
// four, and a sweep per step below that.
//
// The compares are false for a NaN on either side. A NaN in a is last and
// never passed, which is right for every key that is not NaN. A NaN key
// stays at 0 and is given its answer in the last sweep, which also turns the
// bases into 64-bit indices in place, from the end of the block down: n on
// the right, and on the left the index of the first NaN of a, found once per
// call (one load of a[n - 1] when a holds no NaN). One to three leftover
// needles are covered by one more block of four that ends at the last needle.
//
// Fewer than four needles, and arrays of 2^30 elements or more, whose byte
// offsets do not fit 32 bits, take the same steps one needle at a time with
// fcmp and csel (Lscalar).
//
// x0 a, x1 block's needles, x2 block's out, x3 n, x4 needles left,
// x6 the answer of a NaN key, x7 q, x12 r, x13 q/2, x11 needles in the block,
// x9 steps left before the count, x10 h, x14/x15 cursors over keys and
// bases, x16 count, x17 &a[h - 1] (and x12 &a[h/2 - 1] in a sweep of two
// steps, where v7 holds h/2 in bytes), x5-x8 the four needles' bases.
// All four lanes: v28 r (bytes), v29 a[q - 1], v30 the answer of a NaN key,
// v31 h (bytes); for the first sweep v27/v26 the second probe from base 0/r,
// v25 q/2 (bytes), v20-v23 the third probe from base 0, q/2, r, r + q/2,
// v24 q/4 (bytes).
.text
.globl _searchsorted_f32
.p2align 2
_searchsorted_f32:
    cbz     x4, Lret
    cbz     x3, Lzero
    add     x5, x0, x3, lsl #2
    ldur    s0, [x5, #-4]           // a[n - 1]
    mov     x6, x3                  // no NaN in a: a NaN key's answer is n
    fcmp    s0, s0
    b.vc    Lnan_answer
    mov     x7, #0                  // the first NaN is in a[0 .. n - 1]
    sub     x6, x3, #1
Lfind_nan:
    cmp     x7, x6
    b.hs    Lfound_nan
    add     x8, x7, x6
    lsr     x8, x8, #1
    ldr     s0, [x0, x8, lsl #2]
    fcmp    s0, s0
    csel    x6, x8, x6, vs          // a[mid] is NaN: hi = mid
    csinc   x7, x7, x8, vs          // otherwise lo = mid + 1
    b       Lfind_nan
Lfound_nan:
    mov     x6, x7
Lnan_answer:
    clz     x5, x3
    mov     x7, #0x8000000000000000
    lsr     x7, x7, x5              // p
    sub     x12, x3, x7             // r = n - p
    cbnz    x12, Lq_set
    cmp     x7, #1
    b.eq    Lq_set                  // n = 1: q = 1, r = 0
    lsr     x7, x7, #1              // n = p: q = r = p/2
    mov     x12, x7
Lq_set:
    lsr     x13, x7, #1             // q/2
    sub     x17, x0, #4             // &a[-1]
    lsr     x5, x3, #30
    cbnz    x5, Lscalar             // byte offsets do not fit 32 bits
    cmp     x4, #4
    b.lo    Lscalar
    dup     v30.4s, w6
    lsl     x5, x12, #2
    dup     v28.4s, w5              // r, in bytes
    ldr     s29, [x17, x7, lsl #2]
    dup     v29.4s, v29.s[0]        // a[q - 1]
    cmp     x13, #4
    b.lo    Lblock
    ldr     s27, [x17, x13, lsl #2]
    dup     v27.4s, v27.s[0]        // a[q/2 - 1], the second probe from base 0
    add     x5, x12, x13
    ldr     s26, [x17, x5, lsl #2]
    dup     v26.4s, v26.s[0]        // a[r + q/2 - 1], the second probe from base r
    lsl     x5, x13, #2
    dup     v25.4s, w5              // q/2, in bytes
    cmp     x13, #8
    b.lo    Lblock
    lsr     x8, x13, #1             // q/4
    lsl     x5, x8, #2
    dup     v24.4s, w5              // q/4, in bytes
    ldr     s20, [x17, x8, lsl #2]
    dup     v20.4s, v20.s[0]        // the third probe from base 0
    add     x5, x8, x13
    ldr     s21, [x17, x5, lsl #2]
    dup     v21.4s, v21.s[0]        // from base q/2
    add     x5, x8, x12
    ldr     s22, [x17, x5, lsl #2]
    dup     v22.4s, v22.s[0]        // from base r
    add     x5, x5, x13
    ldr     s23, [x17, x5, lsl #2]
    dup     v23.4s, v23.s[0]        // from base r + q/2
Lblock:
    and     x11, x4, #0xfffffffffffffffc
    mov     x5, #256
    cmp     x11, x5
    csel    x11, x11, x5, lo        // needles in the block
    mov     x14, x1
    mov     x15, x2
    lsr     x16, x11, #2
    cmp     x13, #8
    b.hs    Lfirst3
    cmp     x13, #4
    b.hs    Lfirst2
Lfirst:                             // base = (a[q - 1] < key) ? r : 0
    ldr     q0, [x14], #16
    fcmgt   v0.4s, v0.4s, v29.4s
    and     v0.16b, v0.16b, v28.16b
    str     q0, [x15], #16
    subs    x16, x16, #1
    b.ne    Lfirst
    cmp     x13, #2
    b.hs    Lwindow4                // q = 4
    clz     x9, x13                 // q < 4: every step is a sweep
    mov     x5, #65
    sub     x9, x5, x9              // sweeps: log2(q) + 1
    cmp     x13, #1
    csinc   x10, x13, xzr, hs       // h = max(q/2, 1)
    b       Lsweep
    // At q = 8 the first sweep takes the second step as well: its probe is
    // one of two elements, chosen with the first step's mask. It leaves len 4.
Lfirst2:
    ldr     q0, [x14], #16
    fcmgt   v1.4s, v0.4s, v29.4s
    and     v2.16b, v1.16b, v28.16b // base = (a[q - 1] < key) ? r : 0
    bsl     v1.16b, v26.16b, v27.16b // a[base + q/2 - 1]
    fcmgt   v1.4s, v0.4s, v1.4s
    and     v1.16b, v1.16b, v25.16b
    add     v2.4s, v2.4s, v1.4s
    str     q2, [x15], #16
    subs    x16, x16, #1
    b.ne    Lfirst2
    b       Lwindow4
    // From q = 16 it takes the third step as well, whose probe is one of
    // four elements, chosen with the masks of the first two steps.
Lfirst3:
    ldr     q0, [x14], #16
    fcmgt   v1.4s, v0.4s, v29.4s
    and     v2.16b, v1.16b, v28.16b // base = (a[q - 1] < key) ? r : 0
    mov     v3.16b, v1.16b
    bsl     v3.16b, v26.16b, v27.16b // a[base + q/2 - 1]
    fcmgt   v3.4s, v0.4s, v3.4s
    and     v4.16b, v3.16b, v25.16b
    add     v2.4s, v2.4s, v4.4s
    mov     v4.16b, v3.16b
    bsl     v4.16b, v23.16b, v22.16b
    bsl     v3.16b, v21.16b, v20.16b
    bsl     v1.16b, v4.16b, v3.16b  // a[base + q/4 - 1]
    fcmgt   v1.4s, v0.4s, v1.4s
    and     v1.16b, v1.16b, v24.16b
    add     v2.4s, v2.4s, v1.4s
    str     q2, [x15], #16
    subs    x16, x16, #1
    b.ne    Lfirst3
    cmp     x13, #16
    b.lo    Lwindow4                // q = 16: len is 4
    clz     x9, x13
    mov     x5, #59
    sub     x9, x5, x9              // sweeps before the count: log2(q) - 5
    lsr     x10, x13, #2            // h = q/8
    cbz     x9, Lwindow8
Lsweep:
    cmp     x9, #2
    b.lo    Lsweep1
    cmp     x10, #2
    b.lo    Lsweep1
    mov     x5, #131072
    cmp     x3, x5
    b.hi    Lsweep1
    // Two steps in one sweep, while a fits the cache: the bases stay in a
    // register between them, and the second step takes them from it.
    lsl     x5, x10, #2
    dup     v31.4s, w5              // h, in bytes
    lsl     x5, x10, #1
    dup     v7.4s, w5               // h/2, in bytes
    add     x17, x0, x10, lsl #2
    sub     x17, x17, #4            // &a[h - 1]
    add     x12, x0, x10, lsl #1
    sub     x12, x12, #4            // &a[h/2 - 1]
    mov     x14, x1
    mov     x15, x2
    lsr     x16, x11, #2
Lprobe2:
    ldp     w5, w6, [x15]
    ldp     w7, w8, [x15, #8]
    ldr     q1, [x15]
    ldr     q2, [x14], #16
    ldr     s0, [x17, w5, uxtw]
    ldr     s3, [x17, w6, uxtw]
    ldr     s4, [x17, w7, uxtw]
    ldr     s5, [x17, w8, uxtw]
    ins     v0.s[1], v3.s[0]
    ins     v0.s[2], v4.s[0]
    ins     v0.s[3], v5.s[0]
    fcmgt   v0.4s, v2.4s, v0.4s
    mls     v1.4s, v0.4s, v31.4s    // base += h where the compare holds (-1)
    fmov    x5, d1
    mov     x7, v1.d[1]
    lsr     x6, x5, #32
    lsr     x8, x7, #32
    ldr     s0, [x12, w5, uxtw]
    ldr     s3, [x12, w6, uxtw]
    ldr     s4, [x12, w7, uxtw]
    ldr     s5, [x12, w8, uxtw]
    ins     v0.s[1], v3.s[0]
    ins     v0.s[2], v4.s[0]
    ins     v0.s[3], v5.s[0]
    fcmgt   v0.4s, v2.4s, v0.4s
    mls     v1.4s, v0.4s, v7.4s    // base += h where the compare holds (-1)
    str     q1, [x15], #16
    subs    x16, x16, #1
    b.ne    Lprobe2
    lsr     x10, x10, #2
    subs    x9, x9, #2
    b.ne    Lsweep
    b       Lswept
Lsweep1:
    lsl     x5, x10, #2
    dup     v31.4s, w5              // h, in bytes
    add     x17, x0, x10, lsl #2
    sub     x17, x17, #4            // &a[h - 1]
    mov     x14, x1
    mov     x15, x2
    lsr     x16, x11, #2
Lprobe:
    ldp     w5, w6, [x15]
    ldp     w7, w8, [x15, #8]
    ldr     q1, [x15]
    ldr     q2, [x14], #16
    ldr     s0, [x17, w5, uxtw]
    ldr     s3, [x17, w6, uxtw]
    ldr     s4, [x17, w7, uxtw]
    ldr     s5, [x17, w8, uxtw]
    ins     v0.s[1], v3.s[0]
    ins     v0.s[2], v4.s[0]
    ins     v0.s[3], v5.s[0]
    fcmgt   v0.4s, v2.4s, v0.4s
    mls     v1.4s, v0.4s, v31.4s    // base += h where the compare holds (-1)
    str     q1, [x15], #16
    subs    x16, x16, #1
    b.ne    Lprobe
    lsr     x5, x10, #1
    cmp     x5, #0
    csinc   x10, x5, xzr, ne        // h = max(h/2, 1): the last step is h = 1 again
    subs    x9, x9, #1
    b.ne    Lsweep
Lswept:
    cmp     x13, #4
    b.lo    Lwiden_start            // q < 4: the sweeps took every step
    // The count over eight: len is 8, so the answer is base plus the number
    // of a[base .. base + 7] that are < key, and base + 8 <= n.
Lwindow8:
    mov     x14, x1
    mov     x15, x2
    lsr     x16, x11, #2
Lcount8:
    ldp     w5, w6, [x15]
    ldp     w7, w8, [x15, #8]
    ldr     q1, [x15]
    ldr     q2, [x14], #16
    add     x5, x0, w5, uxtw
    add     x6, x0, w6, uxtw
    add     x7, x0, w7, uxtw
    add     x8, x0, w8, uxtw
    ldp     q0, q6, [x5]
    ldp     q3, q7, [x6]
    ldp     q4, q16, [x7]
    ldp     q5, q17, [x8]
    dup     v18.4s, v2.s[0]
    dup     v19.4s, v2.s[1]
    fcmgt   v0.4s, v18.4s, v0.4s
    fcmgt   v6.4s, v18.4s, v6.4s
    fcmgt   v3.4s, v19.4s, v3.4s
    fcmgt   v7.4s, v19.4s, v7.4s
    dup     v18.4s, v2.s[2]
    dup     v19.4s, v2.s[3]
    fcmgt   v4.4s, v18.4s, v4.4s
    fcmgt   v16.4s, v18.4s, v16.4s
    fcmgt   v5.4s, v19.4s, v5.4s
    fcmgt   v17.4s, v19.4s, v17.4s
    add     v0.4s, v0.4s, v6.4s
    add     v3.4s, v3.4s, v7.4s
    add     v4.4s, v4.4s, v16.4s
    add     v5.4s, v5.4s, v17.4s
    addp    v0.4s, v0.4s, v3.4s
    addp    v4.4s, v4.4s, v5.4s
    addp    v0.4s, v0.4s, v4.4s     // minus each needle's count
    shl     v0.4s, v0.4s, #2
    sub     v1.4s, v1.4s, v0.4s
    str     q1, [x15], #16
    subs    x16, x16, #1
    b.ne    Lcount8
    b       Lwiden_start
    // The count over four, from q = 4 to q = 16, where the first sweep
    // leaves len 4.
Lwindow4:
    mov     x14, x1
    mov     x15, x2
    lsr     x16, x11, #2
Lcount4:
    ldp     w5, w6, [x15]
    ldp     w7, w8, [x15, #8]
    ldr     q1, [x15]
    ldr     q2, [x14], #16
    ldr     q16, [x0, w5, uxtw]
    ldr     q17, [x0, w6, uxtw]
    ldr     q18, [x0, w7, uxtw]
    ldr     q19, [x0, w8, uxtw]
    dup     v3.4s, v2.s[0]
    dup     v4.4s, v2.s[1]
    dup     v5.4s, v2.s[2]
    dup     v0.4s, v2.s[3]
    fcmgt   v16.4s, v3.4s, v16.4s
    fcmgt   v17.4s, v4.4s, v17.4s
    fcmgt   v18.4s, v5.4s, v18.4s
    fcmgt   v19.4s, v0.4s, v19.4s
    addp    v16.4s, v16.4s, v17.4s
    addp    v18.4s, v18.4s, v19.4s
    addp    v16.4s, v16.4s, v18.4s  // minus each needle's count
    shl     v16.4s, v16.4s, #2
    sub     v1.4s, v1.4s, v16.4s
    str     q1, [x15], #16
    subs    x16, x16, #1
    b.ne    Lcount4
Lwiden_start:
    // Widen the bases in place, from the end down: group i of four is read
    // from bytes 16i and written to 32i, over groups 2i and 2i + 1, which
    // have been read already.
    lsr     x16, x11, #2
    add     x14, x1, x11, lsl #2
    add     x15, x2, x11, lsl #2
    add     x5, x2, x11, lsl #3
Lwiden:
    ldr     q1, [x15, #-16]!
    ldr     q2, [x14, #-16]!
    ushr    v1.4s, v1.4s, #2        // bytes to elements
    fcmeq   v2.4s, v2.4s, v2.4s     // false for a NaN key
    bif     v1.16b, v30.16b, v2.16b
    uxtl    v3.2d, v1.2s
    uxtl2   v4.2d, v1.4s
    stp     q3, q4, [x5, #-32]!
    subs    x16, x16, #1
    b.ne    Lwiden
    add     x1, x1, x11, lsl #2
    add     x2, x2, x11, lsl #3
    sub     x4, x4, x11
    cmp     x4, #4
    b.hs    Lblock
    cbz     x4, Lret
    mov     x5, #4                  // one to three left: redo the last four
    sub     x5, x5, x4
    sub     x1, x1, x5, lsl #2
    sub     x2, x2, x5, lsl #3
    mov     x4, #4
    b       Lblock
Lret:
    ret
Lzero:                              // n = 0: every answer is 0
    str     xzr, [x2], #8
    subs    x4, x4, #1
    b.ne    Lzero
    ret

    // One needle at a time, the same steps with fcmp and csel. x6 the answer
    // of a NaN key, x7 q, x12 r, x13 q/2, x17 &a[-1].
Lscalar:
    ldr     s0, [x1], #4
    fcmp    s0, s0
    b.vs    Lscalar_nan
    ldr     s1, [x17, x7, lsl #2]   // a[q - 1]
    fcmp    s1, s0
    csel    x8, x12, xzr, mi
    mov     x10, x13
    cbz     x10, Lscalar_last
Lscalar_step:
    add     x5, x8, x10
    ldr     s1, [x17, x5, lsl #2]   // a[base + h - 1]
    fcmp    s1, s0
    csel    x8, x5, x8, mi
    lsr     x10, x10, #1
    cbnz    x10, Lscalar_step
Lscalar_last:
    ldr     s1, [x0, x8, lsl #2]
    fcmp    s1, s0
    cinc    x8, x8, mi
    str     x8, [x2], #8
    subs    x4, x4, #1
    b.ne    Lscalar
    ret
Lscalar_nan:
    str     x6, [x2], #8
    subs    x4, x4, #1
    b.ne    Lscalar
    ret
