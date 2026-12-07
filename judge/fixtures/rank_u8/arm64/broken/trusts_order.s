// BROKEN ON PURPOSE: trusts that a is sorted to keep its search inside a.
// Right whenever a is sorted, and reads up to fifteen bytes past its end on
// some unsorted data, so it is caught only if a is also tried unprepared.
//
// On sorted data the count of elements below a needle w is the index of the
// first element not below it. Arrays of fewer than sixteen elements are
// counted whole. Otherwise the last sixteen elements, from t = n - 16, are one
// block that overlaps the one before it:
//     when a[t] < w: the answer is in that block: t + its elements below w
//     otherwise:     skip blocks of sixteen from the start while the block's
//                    last element is below w, then count in the block found
// On sorted data a[t] >= w stops the skip in time: a block whose last
// element is below w ends before t, so the next block ends before n. On
// unsorted data nothing does, and the next block's last element can lie past
// the end of a.
.text
.globl _rank_u8
.p2align 2
_rank_u8:
    cbz     x4, Ldone
Lneedle:
    ldrb    w5, [x1], #1            // needle w, zero-extended
    mov     x7, #0                  // start of the block that is counted
    mov     x9, x3                  // its length: all of a when n < 16
    cmp     x3, #16
    b.lo    Lcount
    mov     x9, #16
    sub     x7, x3, #16             // t = n - 16
    ldrb    w8, [x0, x7]
    cmp     w8, w5
    b.lo    Lcount                  // a[t] < w: the answer is in the last block
    mov     x7, #0
Lskip:
    add     x10, x7, #15
    ldrb    w8, [x0, x10]           // the block's last element: past the end of a on some unsorted data
    cmp     w8, w5
    b.hs    Lcount
    add     x7, x7, #16
    b       Lskip
Lcount:
    mov     x6, x7                  // the block's start, plus its elements below w
    mov     x10, #0                 // index into the block
    cbz     x9, Lstore
Lelement:
    add     x11, x7, x10
    ldrb    w8, [x0, x11]
    cmp     w8, w5
    cinc    x6, x6, lo
    add     x10, x10, #1
    cmp     x10, x9
    b.lo    Lelement
Lstore:
    str     x6, [x2], #8
    subs    x4, x4, #1
    b.ne    Lneedle
Ldone:
    ret
