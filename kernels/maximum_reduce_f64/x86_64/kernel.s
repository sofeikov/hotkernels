.intel_syntax noprefix
# size_t maximum_reduce_f64(const double *x, double *result, size_t n);
#
# rdi = x, rsi = result, rdx = n (at least 1). Writes to *result the largest
# element, and a NaN if any element is one: np.maximum.reduce(x). Returns 0,
# or -1 (HK_KERNEL_DECLINED) if x holds a signalling NaN.
#
# Entry saves result in r9 and moves n to rsi so the loop paths keep their
# original register layout. Every vector path already tests for NaNs via
# `vcmpunordpd` and jumps to .Lnan/.Lnansmall, which checks the NaN's quiet
# bit (bit 51) and declines if clear. .Lone checks x[0]'s bits directly.
#
# `vmaxpd m, v, m` is "v if v > m, otherwise m": m when v is a NaN. With
# the running maxima m starting at minus infinity, a NaN is ignored at one
# instruction per vector, and m is never a NaN.
# Beside the running values, each pair of vectors gets one
# `vcmpunordpd`, and the kernel returns at the first block that holds a
# NaN: the first NaN of the array, found again from x (.Lnan). Within
# the domain every NaN has the same bits.
#
# Paths, by n:
#   1               x[0]
#   2..3            the first two elements and the last two, 16-byte loads
#   4..16           four vectors: the first, the last, and two between
#                   them, which may repeat the outer ones
#   17..127         blocks of four vectors into four running values;
#                   the last block ends with the array and overlaps the
#                   one before it
#   128..           blocks of eight vectors into eight, the same way; the
#                   blocks between the first and the last start at
#                   multiples of 32 bytes

# From this many elements the kernel keeps eight running values. Setting
# them up and merging them is a dozen instructions.
.set WIDE_MIN_N, 128

.section .rodata
.p2align 5
# Minus infinity in every lane.
.Lident:
    .quad 0xfff0000000000000, 0xfff0000000000000, 0xfff0000000000000, 0xfff0000000000000

# Four vectors at \p into the running values ymm0, ymm7, ymm8 and ymm9.
# Leaves for .Lnan at a NaN.
.macro QUICK p
    vmovupd ymm1, [\p]
    vmovupd ymm2, [\p + 32]
    vmovupd ymm3, [\p + 64]
    vmovupd ymm5, [\p + 96]
    vmaxpd  ymm0, ymm1, ymm0
    vmaxpd  ymm7, ymm2, ymm7
    vmaxpd  ymm8, ymm3, ymm8
    vmaxpd  ymm9, ymm5, ymm9
    vcmpunordpd ymm6, ymm1, ymm2
    vcmpunordpd ymm10, ymm3, ymm5
    vorpd   ymm6, ymm6, ymm10
    vptest  ymm6, ymm6
    jnz     .Lnan
.endm

# Eight vectors at \p: as QUICK, the second four into ymm11 to ymm14.
.macro WIDE p
    vmovupd ymm1, [\p]
    vmovupd ymm2, [\p + 32]
    vmovupd ymm3, [\p + 64]
    vmovupd ymm5, [\p + 96]
    vmaxpd  ymm0, ymm1, ymm0
    vmaxpd  ymm7, ymm2, ymm7
    vmaxpd  ymm8, ymm3, ymm8
    vmaxpd  ymm9, ymm5, ymm9
    vcmpunordpd ymm6, ymm1, ymm2
    vcmpunordpd ymm10, ymm3, ymm5
    vorpd   ymm6, ymm6, ymm10
    vmovupd ymm1, [\p + 128]
    vmovupd ymm2, [\p + 160]
    vmovupd ymm3, [\p + 192]
    vmovupd ymm5, [\p + 224]
    vmaxpd  ymm11, ymm1, ymm11
    vmaxpd  ymm12, ymm2, ymm12
    vmaxpd  ymm13, ymm3, ymm13
    vmaxpd  ymm14, ymm5, ymm14
    vcmpunordpd ymm10, ymm1, ymm2
    vcmpunordpd ymm15, ymm3, ymm5
    vorpd   ymm10, ymm10, ymm15
    vorpd   ymm6, ymm6, ymm10
    vptest  ymm6, ymm6
    jnz     .Lnan
.endm

.text
.globl maximum_reduce_f64
.type maximum_reduce_f64, @function
.p2align 4
maximum_reduce_f64:
    mov     r9, rsi                     # result
    mov     rsi, rdx                    # n
    cmp     rsi, 4
    jb      .Lsmall
    vmovapd ymm4, [rip + .Lident]      # minus infinity in every lane
    cmp     rsi, 16
    ja      .Lblocks
    # ---- 4 to 16 elements: the first vector, the last, and between
    #      them the second and the one before the last, or the nearest of
    #      the two outer ones again.
    lea     rax, [rsi * 8 - 32]         # where the last vector starts
    mov     edx, 32
    cmp     rax, rdx
    cmovb   rdx, rax                    # the second vector: 32 bytes in, or the last
    mov     rcx, rax
    sub     rcx, rdx                    # the third: as far before the last
    vmovupd ymm1, [rdi]
    vmovupd ymm2, [rdi + rdx]
    vmovupd ymm3, [rdi + rcx]
    vmovupd ymm5, [rdi + rax]
    vcmpunordpd ymm6, ymm1, ymm2
    vcmpunordpd ymm10, ymm3, ymm5
    vorpd   ymm6, ymm6, ymm10
    vptest  ymm6, ymm6
    jnz     .Lnan
    vmaxpd  ymm0, ymm1, ymm4            # minus infinity for a NaN
    vmaxpd  ymm2, ymm2, ymm4
    vmaxpd  ymm0, ymm3, ymm0            # the value so far for a NaN
    vmaxpd  ymm2, ymm5, ymm2
    vmaxpd  ymm0, ymm0, ymm2
    # ---- ymm0 = 4 running values, none a NaN.
.Lfinish:
    vextractf128 xmm1, ymm0, 1
    vmaxpd  xmm0, xmm0, xmm1
    vunpckhpd xmm1, xmm0, xmm0
    vmaxsd  xmm0, xmm0, xmm1
    vmovsd  qword ptr [r9], xmm0
    xor     eax, eax
    vzeroupper
    ret

    # ---- From 17 elements: blocks of four vectors into four running
    #      values, the last block ending with the array.
.Lblocks:
    cmp     rsi, WIDE_MIN_N
    jae     .Lwide
    lea     rdx, [rdi + rsi * 8 - 128]  # the last block
    vmovapd ymm0, ymm4
    vmovapd ymm7, ymm4
    vmovapd ymm8, ymm4
    vmovapd ymm9, ymm4
    mov     rax, rdi
.p2align 4
.Lblock:
    QUICK rax
    add     rax, 128
    cmp     rax, rdx
    jb      .Lblock
    QUICK rdx
.Lmerge:
    vmaxpd  ymm0, ymm0, ymm7
    vmaxpd  ymm8, ymm8, ymm9
    vmaxpd  ymm0, ymm0, ymm8
    jmp     .Lfinish

    # ---- From WIDE_MIN_N elements: blocks of eight vectors into eight
    #      running values, the last block ending with the array.
.Lwide:
    lea     rdx, [rdi + rsi * 8 - 256]  # the last block
    vmovapd ymm0, ymm4
    vmovapd ymm7, ymm4
    vmovapd ymm8, ymm4
    vmovapd ymm9, ymm4
    vmovapd ymm11, ymm4
    vmovapd ymm12, ymm4
    vmovapd ymm13, ymm4
    vmovapd ymm14, ymm4
    WIDE rdi
    # The blocks after it start at a multiple of 32 bytes, the first of them
    # inside the first block, so that no load of the loop straddles two
    # cache lines. An x that is not at a multiple of 8 has no such boundary
    # between elements, and its blocks follow the first one directly.
    lea     rax, [rdi + 256]
    mov     ecx, eax
    and     ecx, 31
    xor     r8d, r8d
    test    cl, 7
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
    vmaxpd  ymm0, ymm0, ymm11
    vmaxpd  ymm7, ymm7, ymm12
    vmaxpd  ymm8, ymm8, ymm13
    vmaxpd  ymm9, ymm9, ymm14
    jmp     .Lmerge

    # ---- 1 to 3 elements.
.Lsmall:
    cmp     rsi, 1
    je      .Lone
    vmovapd xmm4, [rip + .Lident]
    # 2 to 3: the first 2 and the last 2, as 16-byte loads.
    vmovupd xmm1, [rdi]
    vmovupd xmm2, [rdi + rsi * 8 - 16]
    vcmpunordpd xmm3, xmm1, xmm2
    vmovmskpd eax, xmm3
    test    eax, eax
    jnz     .Lnansmall
    vmaxpd  xmm1, xmm1, xmm4            # minus infinity for a NaN
    vmaxpd  xmm0, xmm2, xmm1            # the first for a NaN
    vunpckhpd xmm1, xmm0, xmm0
    vmaxsd  xmm0, xmm0, xmm1
    vmovsd  qword ptr [r9], xmm0
    xor     eax, eax
    ret
.Lone:
    mov     rax, qword ptr [rdi]
    mov     rcx, rax
    add     rcx, rcx
    mov     r8, 0xffe0000000000000
    sub     rcx, r8
    jz      .Lone_ok                    # +/-Inf
    shr     rcx, 52
    jz      .Ldecline                   # signalling NaN
.Lone_ok:
    mov     qword ptr [r9], rax
    xor     eax, eax
    ret

    # ---- A NaN is in the array: the first one is found again, a vector at
    #      a time from x, the last vector ending with the array.
.Lnan:
    lea     rdx, [rdi + rsi * 8 - 32]  # the last vector
    mov     rax, rdi
.Lnanscan:
    cmp     rax, rdx
    cmova   rax, rdx
    vmovupd ymm1, [rax]
    vcmpunordpd ymm1, ymm1, ymm1
    vmovmskpd ecx, ymm1
    add     rax, 32
    test    ecx, ecx
    jz      .Lnanscan
    tzcnt   ecx, ecx
    lea     rax, [rax + rcx * 8 - 32]
    mov     rax, qword ptr [rax]
    mov     rcx, 0x0008000000000000     # quiet bit
    test    rax, rcx
    jz      .Ldecline_vzu
    mov     qword ptr [r9], rax
    xor     eax, eax
    vzeroupper
    ret
    # ---- Fewer than 4 elements, one of them a NaN.
.Lnansmall:
    xor     eax, eax
.Lnanone:
    vmovsd  xmm0, qword ptr [rdi + rax * 8]
    inc     rax
    vucomisd xmm0, xmm0
    jnp     .Lnanone
    vmovq   rax, xmm0
    mov     rcx, 0x0008000000000000     # quiet bit
    test    rax, rcx
    jz      .Ldecline
    mov     qword ptr [r9], rax
    xor     eax, eax
    ret
.Ldecline_vzu:
    vzeroupper
.Ldecline:
    mov     rax, -1
    ret
.size maximum_reduce_f64, .-maximum_reduce_f64

.section .note.GNU-stack,"",@progbits
