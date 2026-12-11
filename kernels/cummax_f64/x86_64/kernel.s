.intel_syntax noprefix
# size_t cummax_f64(const double *x, double *out, size_t n);
#
# rdi = x, rsi = out, rdx = n. out[i] = the largest of x[0..i], and a NaN
# from the first NaN on, as np.maximum.accumulate gives it bit for bit
# within the spec's domain: no element is -0.0 and every NaN has one bit
# pattern. out does not overlap x. Returns 0, or -1 (HK_KERNEL_DECLINED)
# if x holds a signalling NaN.
#
# cumfmax_f64's kernel without its NaN handling, and with a test for a NaN
# instead. On the domain the order of the maxima does not matter, so the
# running maximum inside a vector is built as there: two steps, the second
# of each pair of lanes against the first, then the upper pair against the
# lower pair's maximum, the first step's shuffle the integer `vpshufd`,
# which has two ports on this processor. In a block of two vectors the
# second also takes the first's last lane. The output is that against M,
# the running maximum, in every lane, and the next M is M against the
# block's last lane, broadcast: the chain from block to block is one
# `vmaxpd` per eight elements. The next block is loaded before this one is
# stored.
#
# Each block is first tested for a NaN, one `vcmpunordpd` of its two
# vectors. A block that holds one is done one element at a time up to the
# NaN, and from the NaN on the output is that NaN (.Lnanat), stored a vector
# at a time. Up to the first NaN no element is one, so `vmaxpd` is the
# maximum. x[0] a NaN makes the whole output x[0].
#
# The output is first brought to a multiple of 32 bytes, and both buffers are
# prefetched ahead of the blocks; near the end the prefetched address is past
# the arrays, which reads nothing. From STREAM_MIN_BYTES of output the blocks
# store with `vmovntpd`, which does not first read the cache line it
# overwrites.
#
# rdi and rsi point at the ends of the arrays and rcx, negative, counts bytes
# up to zero.

# How far ahead of a block its input and output are prefetched, in bytes: six
# cache lines.
.set PREFETCH_BYTES, 384
# From this many bytes left the output is first brought to a multiple of 32:
# enough for the three elements that may take and one block after them.
.set ALIGN_MIN_BYTES, 64 + 24
# From this many bytes of output left after the head, the blocks store past
# the caches: 24 MB, the third-level cache of this processor.
.set STREAM_MIN_BYTES, 24 * 1024 * 1024

# The running maximum inside the vector \r; \t is scratch.
.macro PREFIX r, t
    vpshufd \t, \r, 0x44               # x0 x0 x2 x2
    vmaxpd  \r, \t, \r                 # x0, x0..x1, x2, x2..x3
    vpermpd \t, \r, 0x50               # a0 a0 a1 a1
    vmaxpd  \r, \t, \r                 # the upper pair against x0..x1
.endm

# Eight elements, loaded in ymm1 and ymm2, none a NaN. Leaves their output
# in ymm7 and ymm8 and the next M in ymm0. The chain from block to block is
# the last `vmaxpd` alone.
.macro PAIR
    PREFIX ymm1, ymm5
    PREFIX ymm2, ymm6
    vpermpd ymm5, ymm1, 0xff            # the first vector's maximum in every lane
    vmaxpd  ymm2, ymm5, ymm2            # the running maximum inside the block
    vpermpd ymm6, ymm2, 0xff            # the block's maximum in every lane
    vmaxpd  ymm7, ymm0, ymm1
    vmaxpd  ymm8, ymm0, ymm2
    vmaxpd  ymm0, ymm0, ymm6            # the next M
.endm

# To \target if the eight elements in ymm1 and ymm2 hold a NaN.
.macro NANTEST target
    vcmpunordpd ymm3, ymm1, ymm2
    vptest  ymm3, ymm3
    jnz     \target
.endm

.text
.globl cummax_f64
.type cummax_f64, @function
.p2align 4
cummax_f64:
    test    rdx, rdx
    jz      .Lreturn
    vmovsd  xmm0, qword ptr [rdi]       # M
    vmovsd  qword ptr [rsi], xmm0
    shl     rdx, 3
    add     rdi, rdx
    add     rsi, rdx
    mov     ecx, 8
    sub     rcx, rdx                    # element 1
    jz      .Lone_check
    vmovapd xmm1, xmm0
    vucomisd xmm0, xmm0
    jp      .Lnanat                     # x[0] is a NaN: so is every output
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
    vucomisd xmm1, xmm1
    jp      .Lnanat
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
    NANTEST .Ltail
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
    NANTEST .Ltail
    PAIR
    vmovupd [rsi + rcx], ymm7
    vmovupd [rsi + rcx + 32], ymm8
    add     rcx, 64
    cmp     rcx, -32
    jg      .Lvectordone
    # ---- One vector of four.
.Lvector:
    vmovupd ymm1, [rdi + rcx]
    vcmpunordpd ymm3, ymm1, ymm1
    vptest  ymm3, ymm3
    jnz     .Ltail
    PREFIX ymm1, ymm2
    vpermpd ymm3, ymm1, 0xff            # the vector's own maximum in every lane
    vmaxpd  ymm2, ymm0, ymm1
    vmaxpd  ymm0, ymm0, ymm3            # the next M
    vmovupd [rsi + rcx], ymm2
    add     rcx, 32
.Lvectordone:
    test    rcx, rcx
    jz      .Ldone

    # ---- One element at a time: up to three at the end, or the elements of
    #      a block that holds a NaN, up to it. M is in xmm0.
.Ltail:
    vmovsd  xmm1, qword ptr [rdi + rcx]
    vucomisd xmm1, xmm1
    jp      .Lnanat
    vmaxsd  xmm0, xmm0, xmm1
    vmovsd  qword ptr [rsi + rcx], xmm0
    add     rcx, 8
    jnz     .Ltail
.Ldone:
    vzeroupper
.Lreturn:
    xor     eax, eax
    ret
.Lone_check:
    vucomisd xmm0, xmm0
    jnp     .Lreturn
    vmovq   rax, xmm0
    mov     r8, 0x0008000000000000
    test    rax, r8
    jz      .Ldecline
    xor     eax, eax
    ret

    # ---- The blocks of an output of STREAM_MIN_BYTES or more, stored past
    #      the caches. The output is not prefetched: these stores do not
    #      read the lines they overwrite.
.p2align 4
.Lstream:
    NANTEST .Lstreamnan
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
.Lstreamnan:
    sfence
    jmp     .Ltail

    # ---- The element at rcx is a NaN, in xmm1: it is every output from
    #      there on. A vector at a time, the last vector ending with the
    #      array, and below four elements one at a time.
.Lnanat:
    vmovq   rax, xmm1
    mov     r8, 0x0008000000000000      # quiet bit
    test    rax, r8
    jz      .Ldecline
    cmp     rcx, -32
    jg      .Lnanone
    vbroadcastsd ymm1, xmm1
.Lnanfill:
    vmovupd [rsi + rcx], ymm1
    add     rcx, 32
    cmp     rcx, -32
    jle     .Lnanfill
    vmovupd [rsi - 32], ymm1
    xor     eax, eax
    vzeroupper
    ret
.Lnanone:
    vmovsd  qword ptr [rsi + rcx], xmm1
    add     rcx, 8
    jnz     .Lnanone
    xor     eax, eax
    vzeroupper
    ret
.Ldecline:
    mov     rax, -1
    vzeroupper
    ret
.size cummax_f64, .-cummax_f64

.section .note.GNU-stack,"",@progbits
