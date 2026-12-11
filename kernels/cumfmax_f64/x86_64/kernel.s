.intel_syntax noprefix
# size_t cumfmax_f64(const double *x, double *out, size_t n);
#
# rdi = x, rsi = out, rdx = n. out[i] = the largest of x[0..i] that is not
# NaN, as np.fmax.accumulate gives it bit for bit: a NaN element changes
# nothing, the output is x[0] for as long as every element so far is NaN, and
# of two equal values the later one is kept, which decides the sign of a
# zero. For n = 2 NumPy has it the other way round: the earlier of two equal
# values and the later of two NaNs. out does not overlap x. Returns 0, or -1
# (HK_KERNEL_DECLINED) if x holds a signalling NaN.
#
# ymm15 accumulates `~v & is_nan(v)` across all loaded elements; at exit bit
# 51 (the quiet bit) is set in ymm15 iff some element was a signalling NaN.
#
# `vmaxpd a, b` is "a if a > b, otherwise b": b when the two are equal and b
# when either is NaN. With the older value as a and the newer as b it keeps
# the later of two equal values, which is the rule wanted. It does not ignore
# a NaN, so every NaN is first replaced by minus infinity, with a `vmaxpd`
# of the element against minus infinity. That changes no output once the
# running value M is a number: M is at least minus infinity, and a tie
# between the two is minus infinity either way. The elements before the first
# number are done one at a time.
#
# From there, four elements per vector. Two steps make the running maximum
# inside the vector: the second of each pair of lanes against the first, then
# the upper pair against the lower pair's maximum. The first step's shuffle
# stays inside the 128-bit halves and is the integer one, `vpshufd`, which
# has two ports on this processor where the others have one. In a block of
# two vectors the second also takes the first's last lane. The output is that
# against M in every lane, and the next M is M against the block's last lane,
# broadcast: the chain from block to block is one `vmaxpd` per eight
# elements. The next block is loaded before this one is stored.
#
# The output is first brought to a multiple of 32 bytes, and both buffers are
# prefetched ahead of the blocks; near the end the prefetched address is past
# the arrays, which reads nothing. From STREAM_MIN_BYTES of output the blocks
# store with `vmovntpd`. An ordinary store first reads the cache line it is
# about to overwrite; this one does not, which takes a third of the memory
# traffic away. The output is then in no cache when the kernel returns, which
# costs a caller nothing at a size no cache holds.
#
# rdi and rsi point at the ends of the arrays and rcx, negative, counts bytes
# up to zero.

# How far ahead of a block its input and output are prefetched, in bytes: six
# cache lines. A block is some 30 operations, so the processor's window holds
# few blocks and does not reach the cache misses ahead by itself.
.set PREFETCH_BYTES, 384
# From this many bytes left the output is first brought to a multiple of 32:
# enough for the three elements that may take and one block after them.
.set ALIGN_MIN_BYTES, 64 + 24
# From this many bytes of output left when M becomes a number, the blocks
# store past the caches: 24 MB, the third-level cache of this processor.
.set STREAM_MIN_BYTES, 24 * 1024 * 1024

.section .rodata
.p2align 5
.Lquiet_bit:
    .quad 0x0008000000000000, 0x0008000000000000, 0x0008000000000000, 0x0008000000000000
.Lneginf:
    .quad 0xfff0000000000000            # minus infinity

# The running maximum inside the vector \r, with every NaN replaced by minus
# infinity first. ymm4 = minus infinity in every lane; \t is scratch.
.macro PREFIX r, t
    vmaxpd  \r, \r, ymm4               # NaN to minus infinity
    vpshufd \t, \r, 0x44               # x0 x0 x2 x2
    vmaxpd  \r, \t, \r                 # x0, x0..x1, x2, x2..x3
    vpermpd \t, \r, 0x50               # a0 a0 a1 a1
    vmaxpd  \r, \t, \r                 # the upper pair against x0..x1
.endm

# Eight elements, loaded in ymm1 and ymm2. Leaves their output in ymm7 and
# ymm8 and the next M in ymm0. The chain from block to block is the last
# `vmaxpd` alone.
.macro PAIR
    vcmpunordpd ymm9, ymm1, ymm1
    vpandn  ymm9, ymm1, ymm9
    vcmpunordpd ymm10, ymm2, ymm2
    vpandn  ymm10, ymm2, ymm10
    vpor    ymm9, ymm9, ymm10
    vpor    ymm15, ymm15, ymm9
    PREFIX ymm1, ymm5
    PREFIX ymm2, ymm6
    vpermpd ymm5, ymm1, 0xff            # the first vector's maximum in every lane
    vmaxpd  ymm2, ymm5, ymm2            # the running maximum inside the block
    vpermpd ymm6, ymm2, 0xff            # the block's maximum in every lane
    vmaxpd  ymm7, ymm0, ymm1
    vmaxpd  ymm8, ymm0, ymm2
    vmaxpd  ymm0, ymm0, ymm6            # the next M
.endm

.text
.globl cumfmax_f64
.type cumfmax_f64, @function
.p2align 4
cumfmax_f64:
    test    rdx, rdx
    jz      .Lzero_ret
    vmovsd  xmm0, qword ptr [rdi]       # M
    vmovsd  qword ptr [rsi], xmm0
    vcmpunordpd xmm15, xmm0, xmm0       # sNaN accumulator (upper 128 bits zero)
    vpandn  xmm15, xmm0, xmm15
    cmp     rdx, 2
    je      .Ltwo
    shl     rdx, 3
    add     rdi, rdx
    add     rsi, rdx
    mov     ecx, 8
    sub     rcx, rdx                    # element 1
    jz      .Lreturn
    vucomisd xmm0, xmm0
    jnp     .Lnumber
    # ---- Every element so far is NaN: the output is x[0] until the first
    #      element that is a number.
.Llead:
    vmovsd  xmm1, qword ptr [rdi + rcx]
    vcmpunordpd xmm9, xmm1, xmm1
    vpandn  xmm9, xmm1, xmm9
    vpor    xmm15, xmm15, xmm9
    vucomisd xmm1, xmm1
    jnp     .Lleadend
    vmovsd  qword ptr [rsi + rcx], xmm0
    add     rcx, 8
    jnz     .Llead
.Lreturn:
    vptest  xmm15, xmmword ptr [rip + .Lquiet_bit]
    jnz     .Ldecline_xmm
.Lzero_ret:
    xor     eax, eax
    ret
.Ldecline_xmm:
    mov     rax, -1
    ret
.Lleadend:
    vmovapd xmm0, xmm1                  # M is that number; its own output comes below

    # ---- M is a number.
.Lnumber:
    vbroadcastsd ymm4, qword ptr [rip + .Lneginf]
    xor     r9d, r9d                    # 1 if the blocks store past the caches
    cmp     rcx, -ALIGN_MIN_BYTES
    jg      .Laligned
    # Up to three elements one at a time until out is a multiple of 32, so
    # that no store of a block straddles two cache lines. An out that is not
    # a multiple of 8 cannot be brought there and is left as it is; the
    # stores past the caches need the multiple of 32, so it does without.
    lea     r8d, [rsi + rcx]
    neg     r8d
    and     r8d, 31                     # bytes until out is a multiple of 32
    test    r8d, 7
    jnz     .Laligned
    cmp     rcx, -STREAM_MIN_BYTES
    setle   r9b
    test    r8d, r8d
    jz      .Laligned
    add     r8, rcx                     # where the head ends
.Lhead:
    vmovsd  xmm1, qword ptr [rdi + rcx]
    vcmpunordpd xmm9, xmm1, xmm1
    vpandn  xmm9, xmm1, xmm9
    vpor    xmm15, xmm15, xmm9
    vmaxsd  xmm1, xmm1, xmm4            # NaN to minus infinity
    vmaxsd  xmm0, xmm0, xmm1
    vmovsd  qword ptr [rsi + rcx], xmm0
    add     rcx, 8
    cmp     rcx, r8
    jne     .Lhead
.Laligned:
    cmp     rcx, -32
    jg      .Ltail
    vbroadcastsd ymm0, xmm0             # M in every lane
    cmp     rcx, -64
    jg      .Lvector
    # ---- Blocks of eight. The next block is loaded before this one is
    #      stored, so that a store just behind the input does not hold up
    #      the loads that follow it.
    vmovupd ymm1, [rdi + rcx]
    vmovupd ymm2, [rdi + rcx + 32]
    cmp     rcx, -128
    jg      .Llastpair
    test    r9d, r9d
    jnz     .Lstream
.p2align 4
.Lpair:
    PAIR
    prefetcht0 [rdi + rcx + PREFETCH_BYTES]
    prefetcht0 [rsi + rcx + PREFETCH_BYTES]
    vmovupd ymm1, [rdi + rcx + 64]
    vmovupd ymm2, [rdi + rcx + 96]
    vmovupd [rsi + rcx], ymm7
    vmovupd [rsi + rcx + 32], ymm8
    add     rcx, 64
    cmp     rcx, -128
    jle     .Lpair
.Llastpair:
    PAIR
    vmovupd [rsi + rcx], ymm7
    vmovupd [rsi + rcx + 32], ymm8
    add     rcx, 64
    cmp     rcx, -32
    jg      .Lvectordone
    # ---- One vector of four.
.Lvector:
    vmovupd ymm1, [rdi + rcx]
    vcmpunordpd ymm9, ymm1, ymm1
    vpandn  ymm9, ymm1, ymm9
    vpor    ymm15, ymm15, ymm9
    PREFIX ymm1, ymm2
    vpermpd ymm3, ymm1, 0xff            # the vector's own maximum in every lane
    vmaxpd  ymm2, ymm0, ymm1
    vmaxpd  ymm0, ymm0, ymm3            # the next M
    vmovupd [rsi + rcx], ymm2
    add     rcx, 32
.Lvectordone:
    test    rcx, rcx
    jz      .Ldone

    # ---- Up to three elements one at a time.
.Ltail:
    vmovsd  xmm1, qword ptr [rdi + rcx]
    vcmpunordpd xmm9, xmm1, xmm1
    vpandn  xmm9, xmm1, xmm9
    vpor    ymm15, ymm15, ymm9          # preserve upper 128 bits of ymm15
    vmaxsd  xmm1, xmm1, xmm4            # NaN to minus infinity
    vmaxsd  xmm0, xmm0, xmm1
    vmovsd  qword ptr [rsi + rcx], xmm0
    add     rcx, 8
    jnz     .Ltail
.Ldone:
    vptest  ymm15, ymmword ptr [rip + .Lquiet_bit]
    jnz     .Ldecline
    xor     eax, eax
    vzeroupper
    ret
.Ldecline:
    mov     rax, -1
    vzeroupper
    ret

    # ---- The blocks of an output of STREAM_MIN_BYTES or more, stored past
    #      the caches. The output is not prefetched: these stores do not
    #      read the lines they overwrite.
.p2align 4
.Lstream:
    PAIR
    prefetcht0 [rdi + rcx + PREFETCH_BYTES]
    vmovupd ymm1, [rdi + rcx + 64]
    vmovupd ymm2, [rdi + rcx + 96]
    vmovntpd [rsi + rcx], ymm7
    vmovntpd [rsi + rcx + 32], ymm8
    add     rcx, 64
    cmp     rcx, -128
    jle     .Lstream
    sfence                              # those stores are ordered before what follows
    jmp     .Llastpair

    # ---- Two elements. xmm0 = x[0], already stored.
.Ltwo:
    vmovsd  xmm1, qword ptr [rdi + 8]
    vcmpunordpd xmm9, xmm1, xmm1
    vpandn  xmm9, xmm1, xmm9
    vpor    xmm15, xmm15, xmm9
    vmaxsd  xmm2, xmm1, xmm0            # x[1] if it is the larger, otherwise x[0]
    vcmpunordsd xmm3, xmm0, xmm0
    vblendvpd xmm2, xmm2, xmm1, xmm3    # x[1] if x[0] is NaN
    vmovsd  qword ptr [rsi + 8], xmm2
    jmp     .Lreturn
.size cumfmax_f64, .-cumfmax_f64

.section .note.GNU-stack,"",@progbits
