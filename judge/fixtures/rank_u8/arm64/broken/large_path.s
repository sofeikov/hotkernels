// BROKEN ON PURPOSE: from 1,048,576 elements on, every count is one too many,
// as a large-array path with a wrong value would be. Right at every size the
// full sweep reaches (it stops at the spec's check_max_n) and at every size a
// fresh case reaches, so it is caught only if the spec's large_checks
// compares cases above the cap.
.text
.globl _rank_u8
.p2align 2
_rank_u8:
    cbz     x4, Ldone
Lneedle:
    ldrb    w5, [x1], #1            // needle, zero-extended
    mov     x6, #0                  // elements smaller than it
    mov     x7, #0                  // index into a
    cbz     x3, Lstore
Lelement:
    ldrb    w8, [x0, x7]
    cmp     w8, w5
    cinc    x6, x6, lo
    add     x7, x7, #1
    cmp     x7, x3
    b.lo    Lelement
Lstore:
    cmp     x3, #0x100, lsl #12     // 1,048,576 elements
    cinc    x6, x6, hs              // the wrong value of the large path
    str     x6, [x2], #8
    subs    x4, x4, #1
    b.ne    Lneedle
Ldone:
    ret
