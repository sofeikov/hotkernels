.intel_syntax noprefix
# void searchsorted_f64(const double *a, const double *v, int64_t *out, size_t n, size_t needles);
#
# rdi = a, rsi = v, rdx = out, rcx = n, r8 = needles. For each needle in v,
# writes the first index i such that a[i] is not less than the needle (side='left').
# a holds n values sorted ascending, NaN last.
#
# One search is a fixed number of steps that depends only on n, with no
# branch on the data:
#
#     lo = 0, len = n
#     while len > 0:
#         half = (len + 1) / 2
#         if a[lo + half - 1] < needle: lo += half
#         len -= half
#
# The answer is always in lo .. lo + len, and lo + len never grows, so every
# probe is inside a whatever the data, sorted or not. A NaN in a (they are last) compares false and is never passed, which is right for
# every needle that is not NaN.
#
# Up to 64 searches run in step, and up to 512 when a does not fit the
# second-level cache. Their positions live in out, which is
# exactly one 64-bit slot per needle, and their needles stay in v. A step is,
# per four searches, a load of the positions, one `vgatherqpd` for the four
# probes, one compare with the needles, one add of `half` under the compare's
# mask, and a store. Nothing in a step waits for another search. Measured on
# this processor, the chain from one step of a search to its next (store,
# load, gather, compare, add) is about thirty cycles long, while a gather can
# start every two or three; with 64 searches in step the sixteen gathers of a
# step fill that time, where four registers of positions leave most of it
# idle. And when a is too large for the caches, the probes of a step are
# cache misses in flight together, where a search done alone has one.
#
# The first step needs no gather: every search probes the same element.
#
# A NaN needle. NumPy orders NaN after everything and equal to itself, so its
# answer is the index of the first NaN of a, or n. The compare above is false
# for it at every step and leaves 0. So the needles are also tested for NaN as
# they are read, and only if one was seen (.Lfixnan) is that index found, with
# one more search of a for its first NaN, and written over the answer of every
# NaN needle.
#
# Paths, by the number of needles:
#   0        nothing
#   1..3     one search at a time, in general registers
#   4..16    four vectors in registers, searched together (.Lsmall); from
#            n = 4 their first three steps take no gather (.Lsmall3)
#   17..     chunks of up to 64 or 512 in step, four per vector; then, if the count
#            is not a multiple of four, one more vector that ends with the
#            last needle and overlaps the one before it
#
# `vgatherqpd` is fast on this processor and slow on some others (older AMD,
# and Intel processors that carry the gather mitigation).
#
# Registers: r9 len, rax the address of a[half - 1], r10 and r11 the byte
# offsets where the chunk starts and ends, rbx the offset inside it (saved
# below the stack pointer). ymm8 half in every lane, ymm9 the gather's mask,
# ymm15 collects "this needle is a NaN".

# Needles per chunk, in bytes of v: 64 while a fits the second-level cache.
.set CHUNK_BYTES, 512
# From this many elements a no longer does (2 MB), and the chunk is larger.
.set LARGE_N, 262144
# Needles per chunk for such an a: 512. The more searches are in step, the
# more cache misses are in flight at once; measured, 256 and 1,024 are both
# about 1.5x faster than 64 from a million elements up, and 1,024 is 10%
# slower than 64 when a is in the second-level cache.
.set LARGE_CHUNK_BYTES, 4096
# Up to this many needles are searched in registers, four vectors at once.
.set SMALL_MAX, 16

# One step for the four searches in \lo against the needles in \key. A gather
# clears its mask register, and it merges into its destination, which is
# therefore one more input: each of the four uses of this macro has a
# destination of its own, so that none waits for another.
.macro PROBE lo, key, tmp
    vpcmpeqd ymm9, ymm9, ymm9
    vgatherqpd \tmp, [rax + \lo * 8], ymm9
    vcmpltpd \tmp, \tmp, \key
    vpand   \tmp, \tmp, ymm8
    vpaddq  \lo, \lo, \tmp
.endm

# The start of a step: half into rax and ymm8, len reduced, and rax turned
# into the address of a[half - 1]. Leaves the zero flag set when this is the
# last step; nothing that follows in a step changes the flags.
.macro HALVE
    lea     rax, [r9 + 1]
    shr     rax, 1
    vmovq   xmm8, rax
    vpbroadcastq ymm8, xmm8
    sub     r9, rax
    lea     rax, [rdi + rax * 8 - 8]
.endm

.text
.globl searchsorted_f64
.type searchsorted_f64, @function
.p2align 4
searchsorted_f64:
    test    r8, r8
    jz      .Lreturn
    cmp     r8, 4
    jb      .Lfew
    cmp     r8, SMALL_MAX
    jbe     .Lsmall
    mov     [rsp - 8], rbx
    mov     eax, CHUNK_BYTES
    mov     r9d, LARGE_CHUNK_BYTES
    cmp     rcx, LARGE_N
    cmovae  eax, r9d
    mov     [rsp - 16], rax             # bytes of v per chunk
    vpxor   xmm15, xmm15, xmm15
    xor     r10d, r10d
    test    rcx, rcx
    jz      .Lempty

.Lchunk:
    mov     rax, r8
    shr     rax, 2
    shl     rax, 5                      # where the whole vectors end
    cmp     r10, rax
    jae     .Lremainder
    mov     r11, r10
    add     r11, [rsp - 16]
    cmp     r11, rax
    cmova   r11, rax                    # where this chunk ends
    # The first step: every search probes a[half - 1].
    mov     r9, rcx
    HALVE
    vbroadcastsd ymm10, qword ptr [rax]
    mov     rbx, r10
.Lfirst:
    vmovupd ymm4, [rsi + rbx]
    vcmpunordpd ymm11, ymm4, ymm4
    vorpd   ymm15, ymm15, ymm11
    vcmpltpd ymm11, ymm10, ymm4
    vpand   ymm11, ymm11, ymm8
    vmovdqu [rdx + rbx], ymm11
    add     rbx, 32
    cmp     rbx, r11
    jb      .Lfirst
    test    r9, r9
    jz      .Lchunkdone
.Lstep:
    HALVE
    mov     rbx, r10
.p2align 5
.Lprobe:
    vmovdqu ymm0, [rdx + rbx]
    vpcmpeqd ymm9, ymm9, ymm9
    vpxor   xmm10, xmm10, xmm10         # a gather merges into its destination: start it afresh
    vgatherqpd ymm10, [rax + ymm0 * 8], ymm9
    vcmpltpd ymm10, ymm10, [rsi + rbx]
    vpand   ymm10, ymm10, ymm8
    vpaddq  ymm0, ymm0, ymm10
    vmovdqu [rdx + rbx], ymm0
    add     rbx, 32
    cmp     rbx, r11
    jb      .Lprobe
    test    r9, r9
    jnz     .Lstep
.Lchunkdone:
    mov     r10, r11
    jmp     .Lchunk

    # ---- The last one to three needles of a count that is not a multiple
    #      of four: the last four needles as one vector, in registers.
.Lremainder:
    test    r8b, 3
    jz      .Lnantest
    lea     r10, [r8 * 8 - 32]
    vmovupd ymm4, [rsi + r10]
    vcmpunordpd ymm11, ymm4, ymm4
    vorpd   ymm15, ymm15, ymm11
    vpxor   xmm0, xmm0, xmm0
    mov     r9, rcx
.Lstep4:
    HALVE
    PROBE   ymm0, ymm4, ymm10
    test    r9, r9
    jnz     .Lstep4
    vmovdqu [rdx + r10], ymm0
    jmp     .Lnantest

    # ---- a is empty: every answer is 0.
.Lempty:
    xor     eax, eax
.Lzero:
    mov     qword ptr [rdx + r10 * 8], rax
    inc     r10
    cmp     r10, r8
    jb      .Lzero
    mov     rbx, [rsp - 8]
    ret

.Lnantest:
    mov     rbx, [rsp - 8]
    vmovmskpd eax, ymm15
    vzeroupper
    test    eax, eax
    jnz     .Lfixnan
.Lreturn:
    ret

    # ---- Four to sixteen needles: four vectors in registers, searched
    #      together. Vector i holds the needles from min(4i, needles - 4), so
    #      a count below sixteen repeats some needles, and their answers are
    #      stored twice with the same value.
.Lsmall:
    lea     r10, [r8 * 8 - 32]          # offset of the last vector
    mov     eax, 32
    cmp     r10, rax
    cmovb   rax, r10
    mov     r9d, 64
    cmp     r10, r9
    cmovb   r9, r10
    mov     r11d, 96
    cmp     r10, r11
    cmovb   r11, r10
    vmovupd ymm4, [rsi]
    vmovupd ymm5, [rsi + rax]
    vmovupd ymm6, [rsi + r9]
    vmovupd ymm7, [rsi + r11]
    mov     [rsp - 8], rax
    mov     [rsp - 16], r9
    mov     [rsp - 24], r11
    vcmpunordpd ymm15, ymm4, ymm5
    vcmpunordpd ymm14, ymm6, ymm7
    vorpd   ymm15, ymm15, ymm14
    cmp     rcx, 4
    jae     .Lsmall3
    vpxor   xmm0, xmm0, xmm0
    vpxor   xmm1, xmm1, xmm1
    vpxor   xmm2, xmm2, xmm2
    vpxor   xmm3, xmm3, xmm3
    mov     r9, rcx
    test    r9, r9
    jz      .Lsmallstore
    # The first step: every search probes a[half - 1].
    HALVE
    vbroadcastsd ymm10, qword ptr [rax]
    vcmpltpd ymm0, ymm10, ymm4
    vcmpltpd ymm1, ymm10, ymm5
    vcmpltpd ymm2, ymm10, ymm6
    vcmpltpd ymm3, ymm10, ymm7
    vpand   ymm0, ymm0, ymm8
    vpand   ymm1, ymm1, ymm8
    vpand   ymm2, ymm2, ymm8
    vpand   ymm3, ymm3, ymm8
    test    r9, r9
    jz      .Lsmallstore
.p2align 4
.Lsmallstep:
    HALVE
    vpxor   xmm10, xmm10, xmm10
    vpxor   xmm11, xmm11, xmm11
    vpxor   xmm12, xmm12, xmm12
    vpxor   xmm13, xmm13, xmm13
    PROBE   ymm0, ymm4, ymm10
    PROBE   ymm1, ymm5, ymm11
    PROBE   ymm2, ymm6, ymm12
    PROBE   ymm3, ymm7, ymm13
    test    r9, r9
    jnz     .Lsmallstep
.Lsmallstore:
    mov     rax, [rsp - 8]
    mov     r9, [rsp - 16]
    mov     r11, [rsp - 24]
    vmovdqu [rdx], ymm0
    vmovdqu [rdx + rax], ymm1
    vmovdqu [rdx + r9], ymm2
    vmovdqu [rdx + r11], ymm3
    vmovmskpd eax, ymm15
    vzeroupper
    test    eax, eax
    jnz     .Lfixnan
    ret

    # ---- The first three steps of four to sixteen searches, when n >= 4,
    #      without a gather. Their probes are seven known elements: a[h1-1]
    #      in the first step; a[h2-1] or a[h1+h2-1] in the second, as the
    #      first went (m1); a[h3-1], a[h2+h3-1], a[h1+h3-1] or
    #      a[h1+h2+h3-1] in the third, as the first two went (m1, m2). Each
    #      needle is compared with all seven at once and the blends pick
    #      the compares the search would have made, so the answer is the
    #      same for any data, sorted or not, and nothing waits for a gather.
    #      Then lo = (m1 & h1) + (m2 & h2) + (m3 & h3). The halves are kept
    #      as vectors below the stack pointer, the needles are read from v.
.Lsmall3:
    mov     r9, rcx
    lea     r10, [r9 + 1]
    shr     r10, 1                      # h1
    sub     r9, r10
    lea     r11, [r9 + 1]
    shr     r11, 1                      # h2
    sub     r9, r11
    lea     rax, [r9 + 1]
    shr     rax, 1                      # h3
    sub     r9, rax                     # len after three steps
    vmovq   xmm0, r10
    vpbroadcastq ymm0, xmm0
    vmovdqu [rsp - 56], ymm0
    vmovq   xmm0, r11
    vpbroadcastq ymm0, xmm0
    vmovdqu [rsp - 88], ymm0
    vmovq   xmm0, rax
    vpbroadcastq ymm0, xmm0
    vmovdqu [rsp - 120], ymm0
    lea     r10, [rdi + r10 * 8]        # a + h1
    shl     r11, 3                      # h2, in bytes
    shl     rax, 3                      # h3, in bytes
    vbroadcastsd ymm8, qword ptr [r10 - 8]          # a[h1-1]
    vbroadcastsd ymm9, qword ptr [rdi + r11 - 8]    # a[h2-1]
    vbroadcastsd ymm10, qword ptr [r10 + r11 - 8]   # a[h1+h2-1]
    vbroadcastsd ymm11, qword ptr [rdi + rax - 8]   # a[h3-1]
    vbroadcastsd ymm13, qword ptr [r10 + rax - 8]   # a[h1+h3-1]
    add     r10, r11                    # a + h1 + h2
    add     r11, rdi                    # a + h2
    vbroadcastsd ymm12, qword ptr [r11 + rax - 8]   # a[h2+h3-1]
    vbroadcastsd ymm14, qword ptr [r10 + rax - 8]   # a[h1+h2+h3-1]
    mov     r10, [rsp - 8]
    mov     r11, [rsp - 16]
    mov     rax, [rsp - 24]
    vcmpltpd ymm4, ymm8, [rsi]            # m1
    vcmpltpd ymm5, ymm9, [rsi]
    vcmpltpd ymm6, ymm10, [rsi]
    vblendvpd ymm5, ymm5, ymm6, ymm4    # m2
    vcmpltpd ymm6, ymm11, [rsi]
    vcmpltpd ymm7, ymm12, [rsi]
    vblendvpd ymm6, ymm6, ymm7, ymm5
    vcmpltpd ymm7, ymm13, [rsi]
    vcmpltpd ymm0, ymm14, [rsi]
    vblendvpd ymm7, ymm7, ymm0, ymm5
    vblendvpd ymm6, ymm6, ymm7, ymm4    # m3
    vpand   ymm0, ymm4, [rsp - 56]
    vpand   ymm5, ymm5, [rsp - 88]
    vpand   ymm6, ymm6, [rsp - 120]
    vpaddq  ymm0, ymm0, ymm5
    vpaddq  ymm0, ymm0, ymm6
    vcmpltpd ymm4, ymm8, [rsi + r10]            # m1
    vcmpltpd ymm5, ymm9, [rsi + r10]
    vcmpltpd ymm6, ymm10, [rsi + r10]
    vblendvpd ymm5, ymm5, ymm6, ymm4    # m2
    vcmpltpd ymm6, ymm11, [rsi + r10]
    vcmpltpd ymm7, ymm12, [rsi + r10]
    vblendvpd ymm6, ymm6, ymm7, ymm5
    vcmpltpd ymm7, ymm13, [rsi + r10]
    vcmpltpd ymm1, ymm14, [rsi + r10]
    vblendvpd ymm7, ymm7, ymm1, ymm5
    vblendvpd ymm6, ymm6, ymm7, ymm4    # m3
    vpand   ymm1, ymm4, [rsp - 56]
    vpand   ymm5, ymm5, [rsp - 88]
    vpand   ymm6, ymm6, [rsp - 120]
    vpaddq  ymm1, ymm1, ymm5
    vpaddq  ymm1, ymm1, ymm6
    vcmpltpd ymm4, ymm8, [rsi + r11]            # m1
    vcmpltpd ymm5, ymm9, [rsi + r11]
    vcmpltpd ymm6, ymm10, [rsi + r11]
    vblendvpd ymm5, ymm5, ymm6, ymm4    # m2
    vcmpltpd ymm6, ymm11, [rsi + r11]
    vcmpltpd ymm7, ymm12, [rsi + r11]
    vblendvpd ymm6, ymm6, ymm7, ymm5
    vcmpltpd ymm7, ymm13, [rsi + r11]
    vcmpltpd ymm2, ymm14, [rsi + r11]
    vblendvpd ymm7, ymm7, ymm2, ymm5
    vblendvpd ymm6, ymm6, ymm7, ymm4    # m3
    vpand   ymm2, ymm4, [rsp - 56]
    vpand   ymm5, ymm5, [rsp - 88]
    vpand   ymm6, ymm6, [rsp - 120]
    vpaddq  ymm2, ymm2, ymm5
    vpaddq  ymm2, ymm2, ymm6
    vcmpltpd ymm4, ymm8, [rsi + rax]            # m1
    vcmpltpd ymm5, ymm9, [rsi + rax]
    vcmpltpd ymm6, ymm10, [rsi + rax]
    vblendvpd ymm5, ymm5, ymm6, ymm4    # m2
    vcmpltpd ymm6, ymm11, [rsi + rax]
    vcmpltpd ymm7, ymm12, [rsi + rax]
    vblendvpd ymm6, ymm6, ymm7, ymm5
    vcmpltpd ymm7, ymm13, [rsi + rax]
    vcmpltpd ymm3, ymm14, [rsi + rax]
    vblendvpd ymm7, ymm7, ymm3, ymm5
    vblendvpd ymm6, ymm6, ymm7, ymm4    # m3
    vpand   ymm3, ymm4, [rsp - 56]
    vpand   ymm5, ymm5, [rsp - 88]
    vpand   ymm6, ymm6, [rsp - 120]
    vpaddq  ymm3, ymm3, ymm5
    vpaddq  ymm3, ymm3, ymm6
    vmovupd ymm4, [rsi]
    vmovupd ymm5, [rsi + r10]
    vmovupd ymm6, [rsi + r11]
    vmovupd ymm7, [rsi + rax]
    test    r9, r9
    jnz     .Lsmallstep
    jmp     .Lsmallstore

    # ---- One to three needles, one search at a time. No 256-bit register is
    #      written here.
.Lfew:
    xor     r10d, r10d                  # needle index
    xor     r11d, r11d                  # set when a needle is a NaN
.Lone:
    vmovsd  xmm0, qword ptr [rsi + r10 * 8]
    xor     eax, eax                    # lo
    mov     r9, rcx
    test    r9, r9
    jz      .Lonestore
.Lonestep:
    lea     r11, [r9 + 1]
    shr     r11, 1                      # half
    sub     r9, r11
    add     r11, rax                    # lo + half
    vucomisd xmm0, qword ptr [rdi + r11 * 8 - 8]
    cmova   rax, r11
    test    r9, r9
    jnz     .Lonestep
.Lonestore:
    mov     [rdx + r10 * 8], rax
    inc     r10
    cmp     r10, r8
    jb      .Lone
    # Any NaN among them? One more pass; three needles at most.
    xor     r10d, r10d
.Lfewnan:
    vmovsd  xmm0, qword ptr [rsi + r10 * 8]
    vucomisd xmm0, xmm0
    jp      .Lfixnan
    inc     r10
    cmp     r10, r8
    jb      .Lfewnan
    ret

    # ---- At least one needle is a NaN: find its answer and write it over
    #      the answer of every NaN needle.
.Lfixnan:
    # The index of the first NaN of a: the same search with "is not NaN" as
    # the test.
    xor     eax, eax
    mov     r9, rcx
    test    r9, r9
    jz      .Lfill
.Lfirstnan:
    lea     r10, [r9 + 1]
    shr     r10, 1                      # half
    sub     r9, r10
    lea     r11, [rax + r10]
    vmovsd  xmm0, qword ptr [rdi + r11 * 8 - 8]
    vucomisd xmm0, xmm0
    cmovnp  rax, r11                    # not a NaN: the first NaN is further on
    test    r9, r9
    jnz     .Lfirstnan
.Lfill:
    xor     r10d, r10d
.Lfillone:
    vmovsd  xmm0, qword ptr [rsi + r10 * 8]
    vucomisd xmm0, xmm0
    jnp     .Lfillnext
    mov     [rdx + r10 * 8], rax
.Lfillnext:
    inc     r10
    cmp     r10, r8
    jb      .Lfillone
    ret
.size searchsorted_f64, .-searchsorted_f64

.section .note.GNU-stack,"",@progbits
