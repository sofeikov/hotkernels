.intel_syntax noprefix
# void searchsorted_f32(const float *a, const float *v, int64_t *out, size_t n, size_t needles);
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
# probe is inside a whatever the data, sorted or not. A NaN in a (they are
# last) compares false and is never passed, which is right for every needle
# that is not NaN.
#
# The float64 kernel's plan with 32-bit positions: up to 128 searches run in
# step, and up to 1,024 when a does not fit the second-level cache, eight to a
# vector. Their positions live in the chunk's own part of out as 32-bit
# values, packed in the first half of it (out has eight bytes per needle),
# and their needles stay in v. A step is, per eight searches, a load of the
# positions, one `vgatherdps` for the eight probes, one compare with the
# needles, one add of `half` under the compare's mask, and a store. When the
# chunk is done its positions are widened to 64-bit answers in place, from
# the end of the chunk down, so that no store reaches a position not yet read.
#
# The first three steps need no gather: every search probes the same element
# first, one of two elements second and one of four third, all known before
# the sweep and chosen with the masks of the compares before (`vblendvps`).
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
#   4..7     one vector in registers: the first four needles and the last four
#   8..      chunks of up to 128 or 1,024 in step, eight per vector; then, if the
#            count is not a multiple of eight, one more vector in registers
#            that ends with the last needle and overlaps the one before it
# An empty a, and an a of 2^31 elements or more, whose positions do not fit
# the gather's signed 32-bit indices, take the one-at-a-time path for every
# needle.
#
# `vgatherdps` is fast on this processor and slow on some others (older AMD,
# and Intel processors that carry the gather mitigation).
#
# Registers: r9 len, rax the address of a[half - 1], rsi and rdx the chunk's
# needles and positions, r10 the bytes of v left in whole vectors, r11 the
# chunk's bytes of v, rbx the offset inside it (saved below the stack
# pointer). ymm8 half in every lane, ymm9 the gather's mask, ymm15 collects
# "this needle is a NaN".

# Needles per chunk, in bytes of v: 128 while a fits the second-level cache.
.set CHUNK_BYTES, 512
# From this many elements a no longer does (2 MB), and the chunk is larger.
.set LARGE_N, 524288
# Needles per chunk for such an a: 1,024.
.set LARGE_CHUNK_BYTES, 4096
# The largest n whose positions fit a signed 32-bit gather index.
.set MAX_N, 0x7fffffff

# One step for the eight searches in \lo against the needles in \key. A gather
# clears its mask register, and it merges into its destination, which is
# therefore one more input: it is cleared first so that no probe waits for
# the one before.
.macro PROBE lo, key, tmp
    vpcmpeqd ymm9, ymm9, ymm9
    vpxor   \tmp, \tmp, \tmp
    vgatherdps \tmp, [rax + \lo * 4], ymm9
    vcmpltps \tmp, \tmp, \key
    vpand   \tmp, \tmp, ymm8
    vpaddd  \lo, \lo, \tmp
.endm

# The start of a step: half into rax and ymm8, len reduced, and rax turned
# into the address of a[half - 1]. Leaves the zero flag set when this is the
# last step.
.macro HALVE
    lea     rax, [r9 + 1]
    shr     rax, 1
    vmovd   xmm8, eax
    vpbroadcastd ymm8, xmm8
    sub     r9, rax
    lea     rax, [rdi + rax * 4 - 4]
.endm

.text
.globl searchsorted_f32
.type searchsorted_f32, @function
.p2align 4
searchsorted_f32:
    test    r8, r8
    jz      .Lreturn
    cmp     r8, 4
    jb      .Lfew
    lea     rax, [rcx - 1]
    cmp     rax, MAX_N - 1
    jae     .Lfew                       # n == 0 or n >= 2^31
    vpxor   xmm15, xmm15, xmm15
    cmp     r8, 8
    jb      .Lsmall
    mov     [rsp - 8], rbx
    mov     [rsp - 24], rsi
    mov     [rsp - 32], rdx
    mov     eax, CHUNK_BYTES
    mov     r9d, LARGE_CHUNK_BYTES
    cmp     rcx, LARGE_N
    cmovae  eax, r9d
    mov     [rsp - 16], rax             # bytes of v per chunk
    mov     r10, r8
    and     r10, -8
    shl     r10, 2                      # bytes of v in whole vectors

.Lchunk:
    mov     r11, [rsp - 16]
    cmp     r11, r10
    cmova   r11, r10                    # this chunk's bytes of v
    # The first three steps need no gather: every search probes a[h1 - 1]
    # first, and then a[h2 - 1] or a[h1 + h2 - 1], chosen by the first
    # compare.
    mov     r9, rcx
    HALVE
    vbroadcastss ymm10, dword ptr [rax]
    jz      .Lfirst1                    # n == 1: one step only
    mov     rbx, rax                    # &a[h1 - 1]
    lea     rax, [r9 + 1]
    shr     rax, 1                      # h2
    vmovd   xmm12, eax
    vpbroadcastd ymm12, xmm12
    sub     r9, rax
    vbroadcastss ymm13, dword ptr [rdi + rax * 4 - 4]
    vbroadcastss ymm14, dword ptr [rbx + rax * 4]
    test    r9, r9
    jnz     .Lthree
    xor     ebx, ebx
.Lfirst2:
    vmovups ymm4, [rsi + rbx]
    vcmpunordps ymm11, ymm4, ymm4
    vorps   ymm15, ymm15, ymm11
    vcmpltps ymm11, ymm10, ymm4
    vblendvps ymm1, ymm13, ymm14, ymm11
    vcmpltps ymm1, ymm1, ymm4
    vpand   ymm11, ymm11, ymm8
    vpand   ymm1, ymm1, ymm12
    vpaddd  ymm11, ymm11, ymm1
    vmovdqu [rdx + rbx], ymm11
    add     rbx, 32
    cmp     rbx, r11
    jb      .Lfirst2
    jmp     .Lwide                      # n is 2 or 3: no step is left
    # And the third probe is one of four elements, a[h3 - 1], a[h2 + h3 - 1],
    # a[h1 + h3 - 1] or a[h1 + h2 + h3 - 1], chosen by the two compares
    # before it.
.Lthree:
    mov     [rsp - 40], r10
    mov     [rsp - 48], r11
    lea     r10, [rdi + rax * 4 - 4]    # &a[h2 - 1]
    lea     rax, [rbx + rax * 4]        # &a[h1 + h2 - 1]
    lea     r11, [r9 + 1]
    shr     r11, 1                      # h3
    sub     r9, r11
    vmovd   xmm7, r11d
    vpbroadcastd ymm7, xmm7
    vbroadcastss ymm2, dword ptr [rdi + r11 * 4 - 4]
    vbroadcastss ymm3, dword ptr [r10 + r11 * 4]
    vbroadcastss ymm5, dword ptr [rbx + r11 * 4]
    vbroadcastss ymm6, dword ptr [rax + r11 * 4]
    mov     r10, [rsp - 40]
    mov     r11, [rsp - 48]
    xor     ebx, ebx
.Lfirst3:
    vmovups ymm4, [rsi + rbx]
    vcmpunordps ymm11, ymm4, ymm4
    vorps   ymm15, ymm15, ymm11
    vcmpltps ymm11, ymm10, ymm4         # first compare
    vblendvps ymm1, ymm13, ymm14, ymm11
    vcmpltps ymm1, ymm1, ymm4           # second
    vblendvps ymm0, ymm2, ymm3, ymm1
    vblendvps ymm9, ymm5, ymm6, ymm1
    vblendvps ymm0, ymm0, ymm9, ymm11
    vcmpltps ymm0, ymm0, ymm4           # third
    vpand   ymm11, ymm11, ymm8
    vpand   ymm1, ymm1, ymm12
    vpand   ymm0, ymm0, ymm7
    vpaddd  ymm11, ymm11, ymm1
    vpaddd  ymm11, ymm11, ymm0
    vmovdqu [rdx + rbx], ymm11
    add     rbx, 32
    cmp     rbx, r11
    jb      .Lfirst3
    test    r9, r9
    jz      .Lwide
    jmp     .Lstep
.Lfirst1:
    xor     ebx, ebx
.Lfirst:
    vmovups ymm4, [rsi + rbx]
    vcmpunordps ymm11, ymm4, ymm4
    vorps   ymm15, ymm15, ymm11
    vcmpltps ymm11, ymm10, ymm4
    vpand   ymm11, ymm11, ymm8
    vmovdqu [rdx + rbx], ymm11
    add     rbx, 32
    cmp     rbx, r11
    jb      .Lfirst
    test    r9, r9
    jz      .Lwide
.Lstep:
    HALVE
    jz      .Llast                      # flags from the sub in HALVE: len is now 0
    xor     ebx, ebx
.p2align 5
.Lprobe:
    vmovdqu ymm0, [rdx + rbx]
    vpcmpeqd ymm9, ymm9, ymm9
    vpxor   xmm10, xmm10, xmm10         # a gather merges into its destination: start it afresh
    vgatherdps ymm10, [rax + ymm0 * 4], ymm9
    vcmpltps ymm10, ymm10, [rsi + rbx]
    vpand   ymm10, ymm10, ymm8
    vpaddd  ymm0, ymm0, ymm10
    vmovdqu [rdx + rbx], ymm0
    add     rbx, 32
    cmp     rbx, r11
    jb      .Lprobe
    jmp     .Lstep
    # The last step goes from the top of the chunk down and stores 64-bit
    # answers: the 32-bit positions at rdx .. rdx + r11 become answers at
    # rdx .. rdx + 2 * r11. The pair of stores for the positions at rbx lands
    # at 2 * rbx and above, past every position still to be read, and the
    # pair at 0 is stored after it is loaded.
.Llast:
    mov     rbx, r11
.p2align 5
.Llastprobe:
    sub     rbx, 32
    vmovdqu ymm0, [rdx + rbx]
    vpcmpeqd ymm9, ymm9, ymm9
    vpxor   xmm10, xmm10, xmm10
    vgatherdps ymm10, [rax + ymm0 * 4], ymm9
    vcmpltps ymm10, ymm10, [rsi + rbx]
    vpand   ymm10, ymm10, ymm8
    vpaddd  ymm0, ymm0, ymm10
    vextracti128 xmm1, ymm0, 1
    vpmovzxdq ymm0, xmm0
    vpmovzxdq ymm1, xmm1
    vmovdqu [rdx + rbx * 2], ymm0
    vmovdqu [rdx + rbx * 2 + 32], ymm1
    test    rbx, rbx
    jnz     .Llastprobe
    jmp     .Lnext
    # n <= 7: the steps without a gather were all; the same widening, without
    # a probe.
.Lwide:
    mov     rbx, r11
.Lwiden:
    sub     rbx, 32
    vpmovzxdq ymm0, xmmword ptr [rdx + rbx + 16]
    vpmovzxdq ymm1, xmmword ptr [rdx + rbx]
    vmovdqu [rdx + rbx * 2 + 32], ymm0
    vmovdqu [rdx + rbx * 2], ymm1
    jnz     .Lwiden                     # flags from the sub
.Lnext:
    add     rsi, r11
    lea     rdx, [rdx + r11 * 2]
    sub     r10, r11
    jnz     .Lchunk

    mov     rbx, [rsp - 8]
    mov     rsi, [rsp - 24]
    mov     rdx, [rsp - 32]
    test    r8b, 7
    jz      .Lnantest
    # The last eight needles as one vector, in two halves of four.
    lea     r10, [r8 * 4 - 32]          # bytes into v of the low half
    lea     r11, [r8 * 4 - 16]          # and of the high half
    jmp     .Lregs

    # ---- Four to seven needles: the first four and the last four, which
    #      overlap, as one vector in registers.
.Lsmall:
    xor     r10d, r10d
    lea     r11, [r8 * 4 - 16]
.Lregs:
    vmovups xmm4, [rsi + r10]
    vinsertf128 ymm4, ymm4, [rsi + r11], 1
    vcmpunordps ymm11, ymm4, ymm4
    vorps   ymm15, ymm15, ymm11
    vpxor   xmm0, xmm0, xmm0
    mov     r9, rcx
.Lstep8:
    HALVE
    PROBE   ymm0, ymm4, ymm10
    test    r9, r9
    jnz     .Lstep8
    vextracti128 xmm1, ymm0, 1
    vpmovzxdq ymm0, xmm0
    vpmovzxdq ymm1, xmm1
    vmovdqu [rdx + r10 * 2], ymm0
    vmovdqu [rdx + r11 * 2], ymm1

.Lnantest:
    vmovmskps eax, ymm15
    vzeroupper
    test    eax, eax
    jnz     .Lfixnan
.Lreturn:
    ret

    # ---- One search at a time: one to three needles, or an a that is empty
    #      or too large for 32-bit positions. No 256-bit register is written
    #      here.
.Lfew:
    xor     r10d, r10d                  # needle index
.Lone:
    vmovss  xmm0, dword ptr [rsi + r10 * 4]
    xor     eax, eax                    # lo
    mov     r9, rcx
    test    r9, r9
    jz      .Lonestore
.Lonestep:
    lea     r11, [r9 + 1]
    shr     r11, 1                      # half
    sub     r9, r11
    add     r11, rax                    # lo + half
    vucomiss xmm0, dword ptr [rdi + r11 * 4 - 4]
    cmova   rax, r11
    test    r9, r9
    jnz     .Lonestep
.Lonestore:
    mov     [rdx + r10 * 8], rax
    inc     r10
    cmp     r10, r8
    jb      .Lone
    # Any NaN among them?
    xor     r10d, r10d
.Lfewnan:
    vmovss  xmm0, dword ptr [rsi + r10 * 4]
    vucomiss xmm0, xmm0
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
    vmovss  xmm0, dword ptr [rdi + r11 * 4 - 4]
    vucomiss xmm0, xmm0
    cmovnp  rax, r11                    # not a NaN: the first NaN is further on
    test    r9, r9
    jnz     .Lfirstnan
.Lfill:
    xor     r10d, r10d
.Lfillone:
    vmovss  xmm0, dword ptr [rsi + r10 * 4]
    vucomiss xmm0, xmm0
    jnp     .Lfillnext
    mov     [rdx + r10 * 8], rax
.Lfillnext:
    inc     r10
    cmp     r10, r8
    jb      .Lfillone
    ret
.size searchsorted_f32, .-searchsorted_f32

.section .note.GNU-stack,"",@progbits
