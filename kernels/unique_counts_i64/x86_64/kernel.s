.intel_syntax noprefix
# void unique_counts_i64(const int64_t *x, int64_t *counts, size_t n,
#                        int64_t lo, size_t span);
#
# rdi = x, rsi = counts, rdx = n, rcx = lo, r8 = span. counts[d] = how many
# of the n elements at x equal lo + d, for d = 0..span-1. An element outside
# that range is ignored.
#
# The difference x - lo is compared with span as an unsigned number, so an
# element below lo is a huge difference and fails the same test as one at or
# past lo + span. Every element counted into counts takes the test, so no
# counter outside counts is ever touched, whatever the data. This is
# bincount_i64 of x - lo, and its paths are bincount_i64's x86-64 ones with
# lo subtracted after each load, but for the pair table, which the window
# below replaces for the ranges it would serve.
#
# The counters are cleared with 32-byte stores, the last ones ending exactly
# at the end of counts and overlapping the ones before; from CLEAR_REP_MIN
# counters with `rep stosq`.
#
# The window. Labels are mostly a few values next to one another: binary
# labels, ten classes. A window of WINDOW values, base .. base + 15 (base is
# a difference, so the values lo + base onwards), is counted in AVX2 with no
# store per element. For the difference e = x - lo - base of each element,
# `vpsllvq` puts 1 << 8e into one accumulator and 1 << 8(e - 8) into a
# second: eight counters of a byte in each 64-bit lane, the first
# accumulator for e = 0..7, the second for 8..15. `vpsllvq` gives zero for a
# shift of 64 or more, which is what e from 8 up gives in the first and e
# below 8 (a huge e - 8) gives in the second. The elements are taken CHUNK
# vectors at a time, with the or of their e kept; the bytes cannot overflow
# in a chunk (CHUNK < 256), and at its end they are added to 32-bit
# counters: bytes to words, the two 64-bit lanes of each 128-bit half added,
# words to doublewords. If the or of the chunk's e is 16 or more, an element
# was outside the window (and 8e may have wrapped), so the chunk's bytes are
# dropped, the chunk is counted again one element at a time into counts,
# and the rest of the array goes the way it would without the window. At
# the end the 32-bit counters are added to counts[base + j], for the j
# with base + j < span; a value of the window outside the range is counted
# in a counter that is never added. The 32-bit counters cannot overflow:
# the window is for n below 2^32.
#
# The narrow window, of NARROW values, is the first accumulator alone: five
# vector instructions per four elements where the wide window takes eight.
# A chunk that misses it is counted again in the wide window, which holds
# the narrow one (and, with a range above WINDOW, four values either side of
# it where the range allows: the narrow counters are added to counts first,
# since base moves), and the rest of the array goes on in the wide window.
# When lo + base is 0, as for labels from zero, e is the element itself,
# and a copy of each loop without the subtraction is taken.
#
# Placing the window. When span <= WINDOW base is 0, and the window is the
# narrow one if the first SAMPLE_W elements are all below lo + NARROW, the
# wide one otherwise. With a wider range the first SAMPLE_W elements are
# read: if all are inside the range and less than WINDOW apart, the window
# is centred on them (base is the smallest less half the values of the
# window they leave free), moved up to 0 or down to span less its values if
# it is past either, so that it starts and ends inside the range and still
# holds them all; it is the narrow window for a sample less than
# NARROW_SAMPLE apart. Otherwise no window.
#
# Without the window, one counter is loaded, incremented and stored per
# element, and an element that repeats the one before it has to wait for
# that store. With up to SECOND_MAX_BINS counters and from SECOND_MIN_N
# elements, if one in eight of the first SAMPLE elements equals its
# successor, every other element is counted in a second table of span
# counters below the stack pointer, added to counts at the end. The second
# table is placed half a page from counts within a page, because a load
# also waits for a store to the same place in another page.
#
# Paths:
#   WINDOW_MIN_N <= n < 2^32 and a window fits             the window
#   else span <= SECOND_MAX_BINS, n >= SECOND_MIN_N, repeats  two tables
#   otherwise                                              one counter per element

# From this many counters `rep stosq` clears them; below it, a loop of
# 32-byte stores, which has no start-up cost.
.set CLEAR_REP_MIN, 512

# Values in the window: two accumulators of eight byte counters per lane.
.set WINDOW, 16
# Values in the narrow window: one accumulator, for a range of at most this
# many values or a sample less than this many apart.
.set NARROW, 8
# With a range above WINDOW, the narrow window is taken for a sample less
# than this many apart, which leaves it two values free either side: ten
# classes are less than eight apart in one sample of sixteen in thirteen,
# and would miss it.
.set NARROW_SAMPLE, 4
# The window is for this many elements and more.
.set WINDOW_MIN_N, 64
# Elements read to place the window when span > WINDOW.
.set SAMPLE_W, 16
# Vectors of four elements per chunk: below 256, so that no byte counter
# overflows, and even, since the loop takes two vectors per step.
.set CHUNK, 64
.set CHUNK_BYTES, CHUNK * 32

# The second table is for at most this many counters, 8 KB of them, and from
# this many elements.
.set SECOND_MAX_BINS, 1024
.set SECOND_MIN_N, 8192
# The second table is used when at least SAMPLE_REPEATS of the first SAMPLE
# elements equal their successor, one in eight.
.set SAMPLE, 256
.set SAMPLE_REPEATS, 32
# A page of memory. A load is held up by an earlier store to the same place
# in another page, so the second table is put half a page from counts.
.set PAGE, 4096
# Bytes of stack: the second table, a page to place it in, and eight so that
# the stack pointer stays a multiple of 16.
.set SECOND_FRAME, SECOND_MAX_BINS * 8 + PAGE + 8

# Registers through the counting: rdi = x, rsi = counts, rdx = elements
# left, r8 = lo, r9 = span.

# The chunk loops of the wide and the narrow window, at \chunk; with \sub
# 0 for lo + base = 0, where e is the element itself and needs no
# subtraction.
.macro WIDE_LOOP chunk, sub
\chunk:
    CHUNK_START
    vpxor   xmm10, xmm10, xmm10
    vpxor   xmm11, xmm11, xmm11
    vpxor   xmm12, xmm12, xmm12
.p2align 4
1:
    WINDOW_VECTOR 0, ymm0, ymm1, \sub
    WINDOW_VECTOR 32, ymm2, ymm3, \sub
    add     rdi, 64
    sub     r11d, 2
    jnz     1b
    vptest  ymm12, [rip + .Lnotwindow]
    jnz     .Lmissed
    FLUSH   ymm10, ymm6, ymm7
    FLUSH   ymm11, ymm8, ymm9
    jmp     \chunk
.endm

.macro NARROW_LOOP chunk, sub
\chunk:
    CHUNK_START
    vpxor   xmm10, xmm10, xmm10
    vpxor   xmm12, xmm12, xmm12
.p2align 4
1:
    NARROW_VECTOR 0, ymm0, ymm1, \sub
    NARROW_VECTOR 32, ymm2, ymm3, \sub
    add     rdi, 64
    sub     r11d, 2
    jnz     1b
    vptest  ymm12, [rip + .Lnotnarrow]
    jnz     .Lmissed8
    FLUSH   ymm10, ymm6, ymm7
    jmp     \chunk
.endm

# To the wide window's loop, the one for lo + base = 0 if it is (rax).
.macro TO_WIDE
    test    rax, rax
    jz      .Lchunkz
    jmp     .Lchunk
.endm

# Count the element at [rdi + \offset] in the table at \table: subtract lo,
# test against span, increment its counter.
.macro COUNT_ELEMENT offset, table=rsi
    mov     rax, [rdi + \offset]
    sub     rax, r8
    cmp     rax, r9
    jae     1f
    inc     qword ptr [\table + rax * 8]
1:
.endm

# The window's constants and accumulators:
#   ymm15  lo + base in each lane
#   ymm14  1 in each lane
#   ymm13  64 in each lane
#   ymm12  the or of the chunk's e
#   ymm10, ymm11  byte counters for e = 0..7 and 8..15
#   ymm6 to ymm9  32-bit counters for e = 0..3, 4..7, 8..11, 12..15, in each
#                 128-bit half
# Count the four elements at [rdi + \offset] in the byte counters. Uses
# \e and \t.
.macro WINDOW_VECTOR offset, e, t, sub
    vmovdqu  \e, [rdi + \offset]
.if \sub
    vpsubq   \e, \e, ymm15
.endif
    vpor     ymm12, ymm12, \e
    vpsllq   \e, \e, 3
    vpsllvq  \t, ymm14, \e
    vpaddq   ymm10, ymm10, \t
    vpsubq   \e, \e, ymm13
    vpsllvq  \t, ymm14, \e
    vpaddq   ymm11, ymm11, \t
.endm

# Count the four elements at [rdi + \offset] in the byte counters of the
# narrow window. Uses \e and \t.
.macro NARROW_VECTOR offset, e, t, sub
    vmovdqu  \e, [rdi + \offset]
.if \sub
    vpsubq   \e, \e, ymm15
.endif
    vpor     ymm12, ymm12, \e
    vpsllq   \e, \e, 3
    vpsllvq  \t, ymm14, \e
    vpaddq   ymm10, ymm10, \t
.endm

# Start a chunk: r11 = its vectors, CHUNK or the even number of whole
# vectors left; rdx = the elements after it; rcx = its first element. To
# .Lwindowend when fewer than eight elements are left.
.macro CHUNK_START
    mov     r11d, CHUNK
    mov     rcx, rdx
    shr     rcx, 3
    jz      .Lwindowend
    add     rcx, rcx
    cmp     rcx, r11
    cmovb   r11, rcx
    mov     rcx, r11
    shl     rcx, 2
    sub     rdx, rcx
    mov     rcx, rdi
.endm

# Add the bytes of \bytes to the 32-bit counters \low (its bytes 0..3 of
# each lane) and \high (bytes 4..7). Uses ymm0 to ymm2; ymm5 is zero.
.macro FLUSH bytes, low, high
    vpunpcklbw ymm0, \bytes, ymm5
    vpunpckhbw ymm1, \bytes, ymm5
    vpaddw     ymm0, ymm0, ymm1
    vpunpcklwd ymm1, ymm0, ymm5
    vpunpckhwd ymm2, ymm0, ymm5
    vpaddd     \low, \low, ymm1
    vpaddd     \high, \high, ymm2
.endm

# A frame larger than a page is lowered a page at a time, with a store into
# each page before the next is taken, so that no frame steps over the guard
# page at the end of a thread's stack, however little stack is left: the
# judge's stack rule, docs/stack-probe-design.md.
.set STACK_PAGE, 4096

# Lower the stack pointer by \bytes, a constant: a page at a time with a
# store into each page, then by the remainder of less than a page, which the
# store before it keeps within a page of touched stack.
.macro LOWER_STACK bytes
.rept (\bytes) / STACK_PAGE
    sub     rsp, STACK_PAGE
    mov     qword ptr [rsp], 0
.endr
.if (\bytes) % STACK_PAGE
    sub     rsp, (\bytes) % STACK_PAGE
.endif
.endm

.text
.globl unique_counts_i64
.type unique_counts_i64, @function
.p2align 4
unique_counts_i64:
    mov     r9, r8                      # span
    mov     r8, rcx                     # lo
    # Clear the span counters.
    mov     rcx, r9
    cmp     rcx, CLEAR_REP_MIN
    jae     .Lclearrep
    cmp     rcx, 4
    jb      .Lclearfew
    vpxor   xmm0, xmm0, xmm0
    cmp     rcx, 8
    jb      .Lclearfour
    lea     r10, [rsi + rcx * 8 - 64]   # the last eight counters
    mov     rax, rsi
.Lclearstep:
    vmovdqu [rax], ymm0
    vmovdqu [rax + 32], ymm0
    add     rax, 64
    cmp     rax, r10
    jb      .Lclearstep
    vmovdqu [r10], ymm0
    vmovdqu [r10 + 32], ymm0
    vzeroupper
    jmp     .Lcount
.Lclearfour:                            # 4 to 7 counters: the first four and the last four
    vmovdqu [rsi], ymm0
    vmovdqu [rsi + rcx * 8 - 32], ymm0
    vzeroupper
    jmp     .Lcount
.Lclearfew:                             # 1 to 3 counters
    mov     qword ptr [rsi + rcx * 8 - 8], 0
    dec     rcx
    jnz     .Lclearfew
    jmp     .Lcount
.Lclearrep:
    mov     r10, rdi
    mov     rdi, rsi
    xor     eax, eax
    rep stosq
    mov     rdi, r10

.Lcount:
    cmp     rdx, WINDOW_MIN_N
    jb      .Lsingle
    mov     rax, rdx
    shr     rax, 32
    jnz     .Lsingle
    xor     r10d, r10d                  # base
    xor     r11d, r11d                  # the narrow window: 0, the wide one
    cmp     r9, WINDOW
    ja      .Lplacing
    # Base 0. The narrow window if the differences of the first SAMPLE_W
    # elements are all below NARROW: their or is.
    vmovq   xmm0, r8
    vpbroadcastq ymm0, xmm0
    vmovdqu ymm1, [rdi]
    vmovdqu ymm2, [rdi + 32]
    vmovdqu ymm3, [rdi + 64]
    vmovdqu ymm4, [rdi + 96]
    vpsubq  ymm1, ymm1, ymm0
    vpsubq  ymm2, ymm2, ymm0
    vpsubq  ymm3, ymm3, ymm0
    vpsubq  ymm4, ymm4, ymm0
    vpor    ymm1, ymm1, ymm2
    vpor    ymm3, ymm3, ymm4
    vpor    ymm1, ymm1, ymm3
    vptest  ymm1, [rip + .Lnotnarrow]
    setz    r11b
    jmp     .Lwindow
.Lplacing:
    # Place the window on the first SAMPLE_W elements: their smallest and
    # largest differences, rax and r11.
    mov     rax, -1
    xor     r11d, r11d
    xor     ecx, ecx
.Lplace:
    mov     r10, [rdi + rcx * 8]
    sub     r10, r8
    cmp     r10, rax
    cmovb   rax, r10
    cmp     r10, r11
    cmova   r11, r10
    inc     ecx
    cmp     ecx, SAMPLE_W
    jb      .Lplace
    cmp     r11, r9
    jae     .Lsingle                    # one is outside the range
    mov     rcx, r11
    sub     rcx, rax
    cmp     rcx, WINDOW
    jae     .Lsingle                    # wider than the window
    # Centre the sample in the window: base = smallest - half the slack,
    # at least 0 and at most span - the window's values. The narrow window
    # when the sample fits it.
    mov     r11d, WINDOW
    cmp     rcx, NARROW_SAMPLE
    jae     .Lcentre
    mov     r11d, NARROW
.Lcentre:
    neg     rcx
    lea     rcx, [rcx + r11 - 1]        # the slack
    shr     rcx, 1
    mov     r10, rax
    sub     r10, rcx
    mov     ecx, 0
    cmovb   r10, rcx
    mov     rcx, r9
    sub     rcx, r11
    cmp     r10, rcx
    cmova   r10, rcx
    shr     r11d, 4
    xor     r11d, 1                     # 1 for the narrow window

.Lwindow:
    lea     rax, [r8 + r10]
    vmovq   xmm15, rax
    vpbroadcastq ymm15, xmm15
    vpbroadcastq ymm14, [rip + .Lconst_one]
    vpbroadcastq ymm13, [rip + .Lsixtyfour]
    vpxor   xmm5, xmm5, xmm5
    vpxor   xmm6, xmm6, xmm6
    vpxor   xmm7, xmm7, xmm7
    vpxor   xmm8, xmm8, xmm8
    vpxor   xmm9, xmm9, xmm9
    test    r11d, r11d
    jnz     .Lnarrow
    TO_WIDE
.Lnarrow:
    test    rax, rax
    jz      .Lchunk8z
    jmp     .Lchunk8

    WIDE_LOOP .Lchunk, 1
    WIDE_LOOP .Lchunkz, 0
    NARROW_LOOP .Lchunk8, 1
    NARROW_LOOP .Lchunk8z, 0

.Lmissed8:
    # An element of the chunk is outside the narrow window: count the
    # chunk again, and the rest, in the wide window, which holds the
    # narrow one and four values either side of it where the range allows.
    mov     r11, rdi
    sub     r11, rcx
    shr     r11, 3                      # the chunk's elements
    add     rdx, r11
    mov     rdi, rcx
    lea     rax, [r8 + r10]
    cmp     r9, WINDOW
    ja      .Lmove
    TO_WIDE                             # base 0 for both
.Lmove:
    # The wide window moves base: add the narrow one's eight counters to
    # counts[base..base+7], all inside the range since base <= span - NARROW,
    # and clear them.
    vextracti128 xmm0, ymm6, 1
    vpaddd  xmm0, xmm0, xmm6
    vpmovzxdq ymm0, xmm0
    vpaddq  ymm0, ymm0, [rsi + r10 * 8]
    vmovdqu [rsi + r10 * 8], ymm0
    vextracti128 xmm0, ymm7, 1
    vpaddd  xmm0, xmm0, xmm7
    vpmovzxdq ymm0, xmm0
    vpaddq  ymm0, ymm0, [rsi + r10 * 8 + 32]
    vmovdqu [rsi + r10 * 8 + 32], ymm0
    vpxor   xmm6, xmm6, xmm6
    vpxor   xmm7, xmm7, xmm7
    sub     r10, (WINDOW - NARROW) / 2
    mov     ecx, 0
    cmovb   r10, rcx
    mov     rcx, r9
    sub     rcx, WINDOW
    cmp     r10, rcx
    cmova   r10, rcx
    lea     rax, [r8 + r10]
    vmovq   xmm15, rax
    vpbroadcastq ymm15, xmm15
    TO_WIDE

.Lmissed:
    # An element of the chunk is outside the window: count the chunk again
    # into counts, one element at a time, and the rest without the window.
    mov     r11, rdi
    sub     r11, rcx
    shr     r11, 3                      # the chunk's elements
    add     rdx, r11
    mov     rdi, rcx

.Lwindowend:
    # counts[base + j] += the 32-bit counter of j, for j < min(WINDOW,
    # span - base): the two halves of each counter register added, the
    # sixteen counters put below the stack pointer.
    vextracti128 xmm0, ymm6, 1
    vpaddd  xmm0, xmm0, xmm6
    vmovdqu [rsp - 64], xmm0
    vextracti128 xmm0, ymm7, 1
    vpaddd  xmm0, xmm0, xmm7
    vmovdqu [rsp - 48], xmm0
    vextracti128 xmm0, ymm8, 1
    vpaddd  xmm0, xmm0, xmm8
    vmovdqu [rsp - 32], xmm0
    vextracti128 xmm0, ymm9, 1
    vpaddd  xmm0, xmm0, xmm9
    vmovdqu [rsp - 16], xmm0
    vzeroupper
    mov     rcx, r9
    sub     rcx, r10
    mov     eax, WINDOW
    cmp     rcx, rax
    cmova   rcx, rax
    lea     rax, [rsi + r10 * 8]        # counts + base
    xor     r10d, r10d
.Ltotals:
    mov     r11d, [rsp - 64 + r10 * 4]
    add     [rax + r10 * 8], r11
    inc     r10
    cmp     r10, rcx
    jb      .Ltotals
    # Fewer than eight elements left when the window reached the end; at
    # least a chunk when it missed.
    cmp     rdx, 8
    jae     .Lsingle
    jmp     .Ltail

.Lsingle:
    cmp     r9, SECOND_MAX_BINS
    ja      .Lonetable
    cmp     rdx, SECOND_MIN_N
    jb      .Lonetable
    # How many of the first SAMPLE elements equal the one after them.
    xor     eax, eax
    xor     ecx, ecx
.Lsample:
    vmovdqu ymm0, [rdi + rcx]
    vpcmpeqq ymm0, ymm0, [rdi + rcx + 8]
    vmovmskpd r10d, ymm0                # a bit for each equal pair
    popcnt  r10d, r10d
    add     eax, r10d
    add     ecx, 32
    cmp     ecx, SAMPLE * 8
    jb      .Lsample
    vzeroupper
    cmp     eax, SAMPLE_REPEATS
    jae     .Ltwotables
.Lonetable:
    mov     r11, rdx
    shr     r11, 2                      # steps of four elements
    jz      .Llast
.p2align 4
.Lfour:
    COUNT_ELEMENT 0
    COUNT_ELEMENT 8
    COUNT_ELEMENT 16
    COUNT_ELEMENT 24
    add     rdi, 32
    dec     r11
    jnz     .Lfour
.Llast:
    and     edx, 3                      # 0 to 3 elements left
.Ltail:
    test    edx, edx
    jz      .Ldone
.Lone:
    COUNT_ELEMENT 0
    add     rdi, 8
    dec     edx
    jnz     .Lone
.Ldone:
    ret

.Ltwotables:
    LOWER_STACK SECOND_FRAME
    lea     r10, [rsi + PAGE / 2]
    sub     r10, rsp
    and     r10, PAGE - 1
    add     r10, rsp                    # the second table, half a page from counts within a page
    vpxor   xmm0, xmm0, xmm0
    lea     rax, [r9 * 8 + 63]
    and     rax, -64                    # its bytes, in whole steps of 64
.Lclearsecond:
    vmovdqu [r10 + rax - 32], ymm0
    vmovdqu [r10 + rax - 64], ymm0
    sub     rax, 64
    jnz     .Lclearsecond
    mov     r11, rdx
    shr     r11, 2                      # steps of four elements, at least one
.p2align 4
.Ltwostep:
    COUNT_ELEMENT 0, rsi
    COUNT_ELEMENT 8, r10
    COUNT_ELEMENT 16, rsi
    COUNT_ELEMENT 24, r10
    add     rdi, 32
    dec     r11
    jnz     .Ltwostep
    # Add the second table to counts: four counters at a time, then one.
    xor     eax, eax
    mov     rcx, r9
    and     rcx, -4
    jz      .Laddone
.Laddfour:
    vmovdqu ymm0, [r10 + rax * 8]
    vpaddq  ymm0, ymm0, [rsi + rax * 8]
    vmovdqu [rsi + rax * 8], ymm0
    add     rax, 4
    cmp     rax, rcx
    jb      .Laddfour
.Laddone:
    cmp     rax, r9
    jae     .Ladded
    mov     rcx, [r10 + rax * 8]
    add     [rsi + rax * 8], rcx
    inc     rax
    jmp     .Laddone
.Ladded:
    vzeroupper
    add     rsp, SECOND_FRAME
    jmp     .Llast                      # 0 to 3 elements left, straight into counts
.size unique_counts_i64, .-unique_counts_i64

.section .rodata
.p2align 3
.Lconst_one:
    .quad 1
.Lsixtyfour:
    .quad 64
.p2align 5
# The bits of an e that is not in the window, 16 and up.
.Lnotwindow:
    .quad -WINDOW, -WINDOW, -WINDOW, -WINDOW
# The same for the narrow window, 8 and up.
.Lnotnarrow:
    .quad -NARROW, -NARROW, -NARROW, -NARROW

.section .note.GNU-stack,"",@progbits
