.intel_syntax noprefix
# size_t fmax_reduce_f32(const float *x, float *result, size_t n);
#
# rdi = x, rsi = result, rdx = n (at least 1). Writes to *result the largest
# element that is not a NaN, and a NaN only if every element is one:
# np.fmax.reduce(x). Returns 0, or -1 (HK_KERNEL_DECLINED) if x holds a
# signalling NaN.
#
# Entry saves result in r9 and moves n to rsi so the loop paths keep their
# original register layout. ymm15 accumulates `~v & is_nan(v)` across every
# loaded vector; at exit bit 22 (the quiet bit) is set iff some element was a
# signalling NaN.
#
# `vmaxps m, v, m` is "v if v > m, otherwise m": m when v is a NaN. With
# the running maxima m starting at minus infinity, a NaN is ignored at one
# instruction per vector, and m is never a NaN.
# The result is minus infinity when every element is a NaN or
# minus infinity; the array is then gone through again for a number
# (.Lidentity), and without one the result is x[0], the one NaN pattern.
#
# Paths, by n:
#   1               x[0]
#   2..3            the first two elements and the last two, 8-byte loads
#   4..7            the first four and the last four, 16-byte loads
#   8..32           four vectors: the first, the last, and two between
#                   them, which may repeat the outer ones
#   33..255         blocks of four vectors into four running values;
#                   the last block ends with the array and overlaps the
#                   one before it
#   256..           blocks of eight vectors into eight, the same way; the
#                   blocks between the first and the last start at
#                   multiples of 32 bytes

# From this many elements the kernel keeps eight running values. Setting
# them up and merging them is a dozen instructions.
.set WIDE_MIN_N, 256

.section .rodata
.p2align 5
# Minus infinity in every lane.
.Lident:
    .long 0xff800000, 0xff800000, 0xff800000, 0xff800000, 0xff800000, 0xff800000, 0xff800000, 0xff800000
.Lquiet_bit:
    .long 0x00400000, 0x00400000, 0x00400000, 0x00400000, 0x00400000, 0x00400000, 0x00400000, 0x00400000

# Accumulate signalling NaN bits from ymm1, ymm2, ymm3, ymm5 into ymm15.
# Clobbers ymm1, ymm2, ymm3, ymm5, ymm6.
.macro SNAN4
    vcmpunordps ymm6, ymm1, ymm1
    vpandn  ymm1, ymm1, ymm6
    vcmpunordps ymm6, ymm2, ymm2
    vpandn  ymm2, ymm2, ymm6
    vpor    ymm1, ymm1, ymm2
    vcmpunordps ymm6, ymm3, ymm3
    vpandn  ymm3, ymm3, ymm6
    vcmpunordps ymm6, ymm5, ymm5
    vpandn  ymm5, ymm5, ymm6
    vpor    ymm3, ymm3, ymm5
    vpor    ymm1, ymm1, ymm3
    vpor    ymm15, ymm15, ymm1
.endm

# Four vectors at \p into the running values ymm0, ymm7, ymm8 and ymm9.
.macro QUICK p
    vmovups ymm1, [\p]
    vmovups ymm2, [\p + 32]
    vmovups ymm3, [\p + 64]
    vmovups ymm5, [\p + 96]
    vmaxps  ymm0, ymm1, ymm0
    vmaxps  ymm7, ymm2, ymm7
    vmaxps  ymm8, ymm3, ymm8
    vmaxps  ymm9, ymm5, ymm9
    SNAN4
.endm

# Eight vectors at \p: as QUICK, the second four into ymm11 to ymm14.
.macro WIDE p
    vmovups ymm1, [\p]
    vmovups ymm2, [\p + 32]
    vmovups ymm3, [\p + 64]
    vmovups ymm5, [\p + 96]
    vmaxps  ymm0, ymm1, ymm0
    vmaxps  ymm7, ymm2, ymm7
    vmaxps  ymm8, ymm3, ymm8
    vmaxps  ymm9, ymm5, ymm9
    SNAN4
    vmovups ymm1, [\p + 128]
    vmovups ymm2, [\p + 160]
    vmovups ymm3, [\p + 192]
    vmovups ymm5, [\p + 224]
    vmaxps  ymm11, ymm1, ymm11
    vmaxps  ymm12, ymm2, ymm12
    vmaxps  ymm13, ymm3, ymm13
    vmaxps  ymm14, ymm5, ymm14
    SNAN4
.endm

.text
.globl fmax_reduce_f32
.type fmax_reduce_f32, @function
.p2align 4
fmax_reduce_f32:
    mov     r9, rsi                     # result
    mov     rsi, rdx                    # n
    cmp     rsi, 8
    jb      .Lsmall
    vmovaps ymm4, [rip + .Lident]      # minus infinity in every lane
    vpxor   xmm15, xmm15, xmm15         # signalling NaN accumulator
    cmp     rsi, 32
    ja      .Lblocks
    # ---- 8 to 32 elements: the first vector, the last, and between
    #      them the second and the one before the last, or the nearest of
    #      the two outer ones again.
    lea     rax, [rsi * 4 - 32]         # where the last vector starts
    mov     edx, 32
    cmp     rax, rdx
    cmovb   rdx, rax                    # the second vector: 32 bytes in, or the last
    mov     rcx, rax
    sub     rcx, rdx                    # the third: as far before the last
    vmovups ymm1, [rdi]
    vmovups ymm2, [rdi + rdx]
    vmovups ymm3, [rdi + rcx]
    vmovups ymm5, [rdi + rax]
    vmaxps  ymm0, ymm1, ymm4            # minus infinity for a NaN
    vmaxps  ymm6, ymm2, ymm4
    vmaxps  ymm0, ymm3, ymm0            # the value so far for a NaN
    vmaxps  ymm6, ymm5, ymm6
    vmaxps  ymm0, ymm0, ymm6
    SNAN4
    # ---- ymm0 = 8 running values, none a NaN.
.Lfinish:
    vptest  ymm15, ymmword ptr [rip + .Lquiet_bit]
    jnz     .Ldecline_vzu
    vextractf128 xmm1, ymm0, 1
    vmaxps  xmm0, xmm0, xmm1
    vmovhlps xmm1, xmm0, xmm0
    vmaxps  xmm0, xmm0, xmm1
    vmovshdup xmm1, xmm0
    vmaxss  xmm0, xmm0, xmm1
    vucomiss xmm0, xmm4
    je      .Lidentity                  # perhaps every element is a NaN
    vmovss  dword ptr [r9], xmm0
    xor     eax, eax
    vzeroupper
    ret

    # ---- From 33 elements: blocks of four vectors into four running
    #      values, the last block ending with the array.
.Lblocks:
    cmp     rsi, WIDE_MIN_N
    jae     .Lwide
    lea     rdx, [rdi + rsi * 4 - 128]  # the last block
    vmovaps ymm0, ymm4
    vmovaps ymm7, ymm4
    vmovaps ymm8, ymm4
    vmovaps ymm9, ymm4
    mov     rax, rdi
.p2align 4
.Lblock:
    QUICK rax
    add     rax, 128
    cmp     rax, rdx
    jb      .Lblock
    QUICK rdx
.Lmerge:
    vmaxps  ymm0, ymm0, ymm7
    vmaxps  ymm8, ymm8, ymm9
    vmaxps  ymm0, ymm0, ymm8
    jmp     .Lfinish

    # ---- From WIDE_MIN_N elements: blocks of eight vectors into eight
    #      running values, the last block ending with the array.
.Lwide:
    lea     rdx, [rdi + rsi * 4 - 256]  # the last block
    vmovaps ymm0, ymm4
    vmovaps ymm7, ymm4
    vmovaps ymm8, ymm4
    vmovaps ymm9, ymm4
    vmovaps ymm11, ymm4
    vmovaps ymm12, ymm4
    vmovaps ymm13, ymm4
    vmovaps ymm14, ymm4
    WIDE rdi
    # The blocks after it start at a multiple of 32 bytes, the first of them
    # inside the first block, so that no load of the loop straddles two
    # cache lines. An x that is not at a multiple of 4 has no such boundary
    # between elements, and its blocks follow the first one directly.
    lea     rax, [rdi + 256]
    mov     ecx, eax
    and     ecx, 31
    xor     r8d, r8d
    test    cl, 3
    cmovnz  ecx, r8d
    sub     rax, rcx
    cmp     rax, rdx
    jae     .Lwidelast
.p2align 4
.Lwideblock:
    WIDE rax
    add     rax, 256
    cmp     rax, rdx
    jb      .Lwideblock
.Lwidelast:
    WIDE rdx
    vmaxps  ymm0, ymm0, ymm11
    vmaxps  ymm7, ymm7, ymm12
    vmaxps  ymm8, ymm8, ymm13
    vmaxps  ymm9, ymm9, ymm14
    jmp     .Lmerge

    # ---- 1 to 7 elements.
.Lsmall:
    cmp     rsi, 1
    je      .Lone
    vmovaps xmm4, [rip + .Lident]
    cmp     rsi, 4
    jae     .Lsmall16
    # 2 or 3: the first two and the last two, as 8-byte loads, each
    # repeated in both halves of the register.
    vmovddup xmm1, qword ptr [rdi]
    vmovddup xmm2, qword ptr [rdi + rsi * 4 - 8]
    jmp     .Lsmallpair
.Lsmall16:
    # 4 to 7: the first 4 and the last 4, as 16-byte loads.
    vmovups xmm1, [rdi]
    vmovups xmm2, [rdi + rsi * 4 - 16]
.Lsmallpair:
    vcmpunordps xmm3, xmm1, xmm1
    vpandn  xmm3, xmm1, xmm3
    vcmpunordps xmm5, xmm2, xmm2
    vpandn  xmm5, xmm2, xmm5
    vpor    xmm3, xmm3, xmm5
    vptest  xmm3, xmmword ptr [rip + .Lquiet_bit]
    jnz     .Ldecline
    vmaxps  xmm1, xmm1, xmm4            # minus infinity for a NaN
    vmaxps  xmm0, xmm2, xmm1            # the first for a NaN
    vmovhlps xmm1, xmm0, xmm0
    vmaxps  xmm0, xmm0, xmm1
    vmovshdup xmm1, xmm0
    vmaxss  xmm0, xmm0, xmm1
    vucomiss xmm0, xmm4
    je      .Lidentity
    vmovss  dword ptr [r9], xmm0
    xor     eax, eax
    ret
.Lone:
    mov     eax, dword ptr [rdi]
    mov     ecx, eax
    add     ecx, ecx
    sub     ecx, 0xff000000
    jz      .Lone_ok                    # +/-Inf
    shr     ecx, 23
    jz      .Ldecline                   # signalling NaN
.Lone_ok:
    mov     dword ptr [r9], eax
    xor     eax, eax
    ret

    # ---- The result is minus infinity: right if one element is a number.
    #      If every element is a NaN, they are of one pattern and the result
    #      is x[0]. From 8 elements the array is gone through again a
    #      vector at a time, the last vector ending with the array.
.Lidentity:
    cmp     rsi, 8
    jb      .Lscansmall
    lea     rdx, [rdi + rsi * 4 - 32]
    vcmpordps ymm1, ymm4, [rdx]         # set in the lanes that hold a number
    mov     rax, rdi
.Lscan:
    vcmpordps ymm2, ymm4, [rax]
    vorps   ymm1, ymm1, ymm2
    add     rax, 32
    cmp     rax, rdx
    jb      .Lscan
    vmovmskps eax, ymm1
    vzeroupper
    test    eax, eax
    jnz     .Lreturn                    # a number: minus infinity stands
    jmp     .Lallnan
.Lscansmall:
    xor     eax, eax
.Lscanone:
    vmovss  xmm1, dword ptr [rdi + rax * 4]
    vucomiss xmm1, xmm1
    jnp     .Lreturn                    # a number: minus infinity stands
    inc     rax
    cmp     rax, rsi
    jb      .Lscanone
.Lallnan:
    vmovss  xmm0, dword ptr [rdi]
.Lreturn:
    vmovss  dword ptr [r9], xmm0
    xor     eax, eax
    ret
.Ldecline_vzu:
    vzeroupper
.Ldecline:
    mov     rax, -1
    ret
.size fmax_reduce_f32, .-fmax_reduce_f32

.section .note.GNU-stack,"",@progbits
