.intel_syntax noprefix
# fft_inexact_c128 — x86-64 AVX-512 (x86-64-v4) clean-room leaf kernel
#
# Prototype:
#   size_t fft_inexact_c128(
#       const double _Complex *x,      # rdi: read-only input, n complex128
#       const double _Complex *tw,     # rsi: read-only stage-packed twiddles, n complex128
#       double _Complex *out,          # rdx: output buffer, n complex128
#       double _Complex *scratch,      # rcx: working buffer, n complex128
#       size_t n,                      # r8:  power-of-two length >= 1
#       int64_t direction,             # r9:  < 0 forward FFT, > 0 inverse FFT
#       double scale                   # xmm0: real output scale factor
#   );
#
# Algorithm:
#   Out-of-place auto-sorting Stockham FFT with fused radix-16 stages for
#   L1D-resident transforms (`64 <= n <= 1024`, keeping all 16 intermediate
#   elements in zmm0..zmm15 with zero spills and avoiding 4 KiB L1D set
#   conflicts at larger n), specialized m = 4 stage, and 2x-unrolled radix-4
#   and trailing radix-2 stages for larger n.
#   Processes four interleaved complex128 elements per 512-bit ZMM register
#   (`[re0, im0, re1, im1, re2, im2, re3, im3]`).
#   Stage 0 checks IEEE-754 exponent bits via integer AVX-512F (`vpandd` +
#   `vpmaxud`) without touching FP flags; any component with biased exponent
#   >= 0x700 (|v| >= 2^769, inf, or any NaN) returns HK_KERNEL_DECLINED (-1).
#   Uses zmm30 = conj mask, zmm31 = scale * conj mask.
#
# Runs vzeroupper before every ret that executes after touching any ymm/zmm.
# Uses only x86-64-v4 instructions. No external calls, no writable data.

.macro LOAD_TW_PD wr, wi, ptr
    vmovupd \wr, [\ptr]
    vpermilpd \wi, \wr, 0xFF
    vmovddup \wr, \wr
.endm

.macro CMUL_PD dst, src, wr, wi
    vpermilpd \dst, \src, 0x55
    vmulpd  \dst, \dst, \wi
    vfmaddsub231pd \dst, \src, \wr
.endm

# In-place radix-4 butterfly on (r0, r1, r2, r3) with twiddles in zmm16..zmm21.
.macro R4_BF_PD r0, r1, r2, r3
    CMUL_PD zmm22, \r1, zmm16, zmm17
    CMUL_PD zmm23, \r2, zmm18, zmm19
    CMUL_PD zmm24, \r3, zmm20, zmm21

    vaddpd  zmm25, \r0, zmm23
    vsubpd  zmm26, \r0, zmm23
    vaddpd  zmm27, zmm22, zmm24
    vsubpd  zmm28, zmm22, zmm24

    vaddpd  \r0, zmm25, zmm27
    vsubpd  \r2, zmm25, zmm27
    vpermilpd zmm28, zmm28, 0x55
    vxorpd  zmm28, zmm28, zmm30
    vaddpd  \r1, zmm26, zmm28
    vsubpd  \r3, zmm26, zmm28
.endm

# Out-of-place radix-4 butterfly storing to p0..p3, optionally scaled by zmm31.
.macro R4_BF_STORE_PD r0, r1, r2, r3, p0, p1, p2, p3, scale=0
    CMUL_PD zmm22, \r1, zmm16, zmm17
    CMUL_PD zmm23, \r2, zmm18, zmm19
    CMUL_PD zmm24, \r3, zmm20, zmm21

    vaddpd  zmm25, \r0, zmm23
    vsubpd  zmm26, \r0, zmm23
    vaddpd  zmm27, zmm22, zmm24
    vsubpd  zmm28, zmm22, zmm24

    vaddpd  zmm22, zmm25, zmm27
    vsubpd  zmm24, zmm25, zmm27
    vpermilpd zmm28, zmm28, 0x55
    vxorpd  zmm28, zmm28, zmm30
    vaddpd  zmm23, zmm26, zmm28
    vsubpd  zmm25, zmm26, zmm28
.if \scale
    vmulpd  zmm22, zmm22, zmm31
    vmulpd  zmm23, zmm23, zmm31
    vmulpd  zmm24, zmm24, zmm31
    vmulpd  zmm25, zmm25, zmm31
.endif
    vmovupd [\p0], zmm22
    vmovupd [\p1], zmm23
    vmovupd [\p2], zmm24
    vmovupd [\p3], zmm25
.endm

.section .rodata
.p2align 6
.Lconst_abs_hi:
    .long 0x00000000, 0x7FFFFFFF, 0x00000000, 0x7FFFFFFF
    .long 0x00000000, 0x7FFFFFFF, 0x00000000, 0x7FFFFFFF
    .long 0x00000000, 0x7FFFFFFF, 0x00000000, 0x7FFFFFFF
    .long 0x00000000, 0x7FFFFFFF, 0x00000000, 0x7FFFFFFF
.Lconst_conj:
    .quad 0x0000000000000000, 0x8000000000000000
    .quad 0x0000000000000000, 0x8000000000000000
    .quad 0x0000000000000000, 0x8000000000000000
    .quad 0x0000000000000000, 0x8000000000000000

.text
.globl fft_inexact_c128
.type fft_inexact_c128, @function
.p2align 4

fft_inexact_c128:
    cmp     r8, 4
    ja      .Llarge_entry
    cmp     r8, 1
    je      .Ln1
    cmp     r8, 2
    je      .Ln2
    jmp     .Ln4

# ---- n == 1 ---------------------------------------------------------------
.Ln1:
    mov     rax, [rdi]
    mov     r10, [rdi + 8]
    movabs  r11, 0x7FF0000000000000
    movabs  rcx, 0x7000000000000000
    and     rax, r11
    cmp     rax, rcx
    jae     .Ldecline_nosave
    and     r10, r11
    cmp     r10, rcx
    jae     .Ldecline_nosave
    vmovddup xmm0, xmm0
    vmovupd xmm1, [rdi]
    vmulpd  xmm1, xmm1, xmm0
    vmovupd [rdx], xmm1
    xor     eax, eax
    ret

# ---- n == 2 ---------------------------------------------------------------
.Ln2:
    vmovupd ymm1, [rdi]
    vpandd  ymm2, ymm1, [rip + .Lconst_abs_hi]
    vextracti128 xmm3, ymm2, 1
    vpmaxud xmm2, xmm2, xmm3
    vpshufd xmm3, xmm2, 0x4E
    vpmaxud xmm2, xmm2, xmm3
    vpshufd xmm3, xmm2, 0xB1
    vpmaxud xmm2, xmm2, xmm3
    vmovd   eax, xmm2
    cmp     eax, 0x70000000
    jae     .Ldecline_nosave_vzu
    vmovddup xmm0, xmm0
    vmovupd xmm2, [rdi + 16]
    vaddpd  xmm3, xmm1, xmm2
    vsubpd  xmm4, xmm1, xmm2
    vmulpd  xmm3, xmm3, xmm0
    vmulpd  xmm4, xmm4, xmm0
    vmovupd [rdx], xmm3
    vmovupd [rdx + 16], xmm4
    xor     eax, eax
    vzeroupper
    ret

# ---- n == 4 ---------------------------------------------------------------
.Ln4:
    vmovupd ymm1, [rdi]
    vmovupd ymm2, [rdi + 32]
    vmovdqa32 ymm5, [rip + .Lconst_abs_hi]
    vpandd  ymm3, ymm1, ymm5
    vpandd  ymm4, ymm2, ymm5
    vpmaxud ymm3, ymm3, ymm4
    vextracti128 xmm4, ymm3, 1
    vpmaxud xmm3, xmm3, xmm4
    vpshufd xmm4, xmm3, 0x4E
    vpmaxud xmm3, xmm3, xmm4
    vpshufd xmm4, xmm3, 0xB1
    vpmaxud xmm3, xmm3, xmm4
    vmovd   eax, xmm3
    cmp     eax, 0x70000000
    jae     .Ldecline_nosave_vzu

    vmovapd ymm6, [rip + .Lconst_conj]
    vbroadcastsd ymm7, xmm0
    test    r9, r9
    jle     .Ln4_fwd
    vxorpd  ymm1, ymm1, ymm6
    vxorpd  ymm2, ymm2, ymm6
    vxorpd  ymm7, ymm7, ymm6
.Ln4_fwd:
    vaddpd  ymm3, ymm1, ymm2
    vsubpd  ymm4, ymm1, ymm2
    vextractf128 xmm5, ymm3, 1
    vextractf128 xmm8, ymm4, 1
    vaddpd  xmm9, xmm3, xmm5
    vsubpd  xmm10, xmm3, xmm5
    vpermilpd xmm8, xmm8, 0x5
    vxorpd  xmm8, xmm8, xmm6
    vaddpd  xmm11, xmm4, xmm8
    vsubpd  xmm12, xmm4, xmm8
    vinsertf128 ymm9, ymm9, xmm11, 1
    vinsertf128 ymm10, ymm10, xmm12, 1
    vmulpd  ymm9, ymm9, ymm7
    vmulpd  ymm10, ymm10, ymm7
    vmovupd [rdx], ymm9
    vmovupd [rdx + 32], ymm10
    xor     eax, eax
    vzeroupper
    ret

.Ldecline_nosave_vzu:
    vzeroupper
.Ldecline_nosave:
    mov     rax, -1
    ret

# ---- n >= 8 ---------------------------------------------------------------
.Llarge_entry:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 136

    # Stack locals (16-byte aligned rsp):
    #   [rsp + 0]   = inv (0 or 1)
    #   [rsp + 8]   = n
    #   [rsp + 16]  = src
    #   [rsp + 24]  = dst
    #   [rsp + 32]  = twp
    #   [rsp + 40]  = kB_cnt / pa_end
    #   [rsp + 48]  = step_bytes / quarter_bytes
    #   [rsp + 56]  = m_bytes
    #   [rsp + 64]  = m
    #   [rsp + 72]  = twB1
    #   [rsp + 80]  = twA1
    #   [rsp + 88]  = is_final
    #   [rsp + 96]  = spare
    #   [rsp + 104] = jb
    #   [rsp + 112] = out_base
    #   [rsp + 120] = in_base
    mov     [rsp + 8], r8
    mov     [rsp + 32], rsi
    xor     eax, eax
    test    r9, r9
    setg    al
    mov     [rsp + 0], rax

    # zmm30 = conj mask, zmm31 = scale * (inv ? conj : 1).
    vmovapd zmm30, [rip + .Lconst_conj]
    vbroadcastsd zmm31, xmm0
    test    rax, rax
    jz      .Lscale_ready
    vxorpd  zmm31, zmm31, zmm30
.Lscale_ready:

    # Exact pass parity: fused radix-16 runs for 64 <= n <= 1024 (L1D-resident).
    tzcnt   r10, r8                     # p = log2(n)
    cmp     r8, 64
    jb      .Lr4_parity
    cmp     r8, 1024
    ja      .Lr4_parity
    sub     r10, 2                      # rem after Stage 0 (m = 4)
    mov     r11, r10
    shr     r11, 2                      # r16_cnt = rem >> 2
    and     r10, 3                      # rem_tail = rem & 3
    mov     r12, r10
    shr     r12, 1                      # bit 1
    and     r10, 1                      # bit 0
    add     r11, r12
    add     r11, r10
    inc     r11                         # total = 1 (Stage 0) + passes after Stage 0
    test    r11, 1
    jmp     .Lpick_dst
.Lr4_parity:
    inc     r10
    shr     r10, 1
    test    r10, 1
.Lpick_dst:
    mov     r11, rcx                    # dst if even
    mov     r12, rdx                    # other if even
    cmovnz  r11, rdx                    # dst if odd
    cmovnz  r12, rcx                    # other if odd
    mov     [rsp + 24], r11
    mov     [rsp + 16], r12

    vmovdqa32 zmm12, [rip + .Lconst_abs_hi]
    vpxord  zmm13, zmm13, zmm13
    vpxord  zmm11, zmm11, zmm11
    test    rax, rax
    jz      .Lstage0_mask_ready
    vmovapd zmm11, zmm30
.Lstage0_mask_ready:

    cmp     r8, 8
    je      .Ln8_stage0

    # ---- Stage 0 for n >= 16 ----------------------------------------------
    mov     r10, r8
    shr     r10, 2
    mov     r12, r10
    shl     r12, 4
    mov     r13, rdi
    lea     r14, [r13 + r12]
    lea     r15, [r14 + r12]
    lea     rbx, [r15 + r12]
    mov     rbp, r11
    shr     r10, 2

.p2align 4
.Lstage0_loop:
    vmovupd zmm0, [r13]
    vmovupd zmm1, [r14]
    vmovupd zmm2, [r15]
    vmovupd zmm3, [rbx]

    vpandd  zmm4, zmm0, zmm12
    vpandd  zmm5, zmm1, zmm12
    vpandd  zmm6, zmm2, zmm12
    vpandd  zmm7, zmm3, zmm12
    vpmaxud zmm4, zmm4, zmm5
    vpmaxud zmm6, zmm6, zmm7
    vpmaxud zmm4, zmm4, zmm6
    vpmaxud zmm13, zmm13, zmm4

    vxorpd  zmm0, zmm0, zmm11
    vxorpd  zmm1, zmm1, zmm11
    vxorpd  zmm2, zmm2, zmm11
    vxorpd  zmm3, zmm3, zmm11

    vaddpd  zmm4, zmm0, zmm2
    vsubpd  zmm5, zmm0, zmm2
    vaddpd  zmm6, zmm1, zmm3
    vsubpd  zmm7, zmm1, zmm3

    vaddpd  zmm0, zmm4, zmm6
    vsubpd  zmm2, zmm4, zmm6
    vpermilpd zmm7, zmm7, 0x55
    vxorpd  zmm7, zmm7, zmm30
    vaddpd  zmm1, zmm5, zmm7
    vsubpd  zmm3, zmm5, zmm7

    vshuff64x2 zmm4, zmm0, zmm1, 0x88
    vshuff64x2 zmm5, zmm0, zmm1, 0xDD
    vshuff64x2 zmm6, zmm2, zmm3, 0x88
    vshuff64x2 zmm7, zmm2, zmm3, 0xDD
    vshuff64x2 zmm0, zmm4, zmm6, 0x88
    vshuff64x2 zmm1, zmm5, zmm7, 0x88
    vshuff64x2 zmm2, zmm4, zmm6, 0xDD
    vshuff64x2 zmm3, zmm5, zmm7, 0xDD
    vmovupd [rbp], zmm0
    vmovupd [rbp + 64], zmm1
    vmovupd [rbp + 128], zmm2
    vmovupd [rbp + 192], zmm3

    add     r13, 64
    add     r14, 64
    add     r15, 64
    add     rbx, 64
    add     rbp, 256
    dec     r10
    jnz     .Lstage0_loop
    jmp     .Lstage0_exp_check

# ---- Stage 0 for n == 8 ---------------------------------------------------
.Ln8_stage0:
    vmovupd ymm0, [rdi]
    vmovupd ymm1, [rdi + 32]
    vmovupd ymm2, [rdi + 64]
    vmovupd ymm3, [rdi + 96]

    vpandd  ymm4, ymm0, ymm12
    vpandd  ymm5, ymm1, ymm12
    vpandd  ymm6, ymm2, ymm12
    vpandd  ymm7, ymm3, ymm12
    vpmaxud ymm4, ymm4, ymm5
    vpmaxud ymm6, ymm6, ymm7
    vpmaxud ymm4, ymm4, ymm6
    vpmaxud zmm13, zmm13, zmm4

    vxorpd  ymm0, ymm0, ymm11
    vxorpd  ymm1, ymm1, ymm11
    vxorpd  ymm2, ymm2, ymm11
    vxorpd  ymm3, ymm3, ymm11

    vaddpd  ymm4, ymm0, ymm2
    vsubpd  ymm5, ymm0, ymm2
    vaddpd  ymm6, ymm1, ymm3
    vsubpd  ymm7, ymm1, ymm3

    vaddpd  ymm0, ymm4, ymm6
    vsubpd  ymm2, ymm4, ymm6
    vpermilpd ymm7, ymm7, 0x5
    vxorpd  ymm7, ymm7, ymm30
    vaddpd  ymm1, ymm5, ymm7
    vsubpd  ymm3, ymm5, ymm7

    vperm2f128 ymm4, ymm0, ymm1, 0x20
    vperm2f128 ymm5, ymm2, ymm3, 0x20
    vperm2f128 ymm6, ymm0, ymm1, 0x31
    vperm2f128 ymm7, ymm2, ymm3, 0x31
    vmovupd [r11], ymm4
    vmovupd [r11 + 32], ymm5
    vmovupd [r11 + 64], ymm6
    vmovupd [r11 + 96], ymm7

.Lstage0_exp_check:
    vextracti64x4 ymm4, zmm13, 1
    vpmaxud ymm13, ymm13, ymm4
    vextracti128 xmm4, ymm13, 1
    vpmaxud xmm13, xmm13, xmm4
    vpshufd xmm4, xmm13, 0x4E
    vpmaxud xmm13, xmm13, xmm4
    vpshufd xmm4, xmm13, 0xB1
    vpmaxud xmm13, xmm13, xmm4
    vmovd   eax, xmm13
    cmp     eax, 0x70000000
    jae     .Ldecline

    mov     rax, [rsp + 16]
    mov     rdx, [rsp + 24]
    mov     [rsp + 16], rdx
    mov     [rsp + 24], rax

    mov     r8, [rsp + 8]
    cmp     r8, 8
    je      .Ln8_radix2
    cmp     r8, 16
    je      .Ln16_radix4_final

    # If 64 <= n <= 1024, jump straight to fused radix-16 starting at m = 4!
    mov     rbp, 4
    cmp     r8, 64
    jb      .Lm4_specialized
    cmp     r8, 1024
    jbe     .Lradix16_check

.Lm4_specialized:
    # ---- Specialized m = 4 intermediate stage (n == 32 or n > 1024) -------
    mov     rax, [rsp + 32]
    vmovupd zmm4, [rax]
    vmovddup zmm16, zmm4
    vpermilpd zmm17, zmm4, 0xFF
    vmovupd zmm4, [rax + 64]
    vmovddup zmm18, zmm4
    vpermilpd zmm19, zmm4, 0xFF
    vmovupd zmm4, [rax + 128]
    vmovddup zmm20, zmm4
    vpermilpd zmm21, zmm4, 0xFF

    mov     r10, r8
    shl     r10, 2                      # quarter_bytes = n * 4
    mov     rdi, [rsp + 16]
    lea     rsi, [rdi + r10]
    lea     rdx, [rsi + r10]
    lea     rcx, [rdx + r10]
    mov     r12, [rsp + 24]
    mov     rbx, r8
    shr     rbx, 5                      # (n / 16) / 2 >= 1

.p2align 4
.Lm4_mid_k2:
    vmovupd zmm0, [rdi]
    vmovupd zmm1, [rsi]
    vmovupd zmm2, [rdx]
    vmovupd zmm3, [rcx]
    vmovupd zmm22, [rdi + 64]
    vmovupd zmm23, [rsi + 64]
    vmovupd zmm24, [rdx + 64]
    vmovupd zmm25, [rcx + 64]

    vpermilpd zmm6, zmm1, 0x55
    vpermilpd zmm7, zmm2, 0x55
    vpermilpd zmm8, zmm3, 0x55
    vmulpd  zmm6, zmm6, zmm17
    vmulpd  zmm7, zmm7, zmm19
    vmulpd  zmm8, zmm8, zmm21
    vfmaddsub231pd zmm6, zmm1, zmm16
    vfmaddsub231pd zmm7, zmm2, zmm18
    vfmaddsub231pd zmm8, zmm3, zmm20

    vpermilpd zmm26, zmm23, 0x55
    vpermilpd zmm27, zmm24, 0x55
    vpermilpd zmm28, zmm25, 0x55
    vmulpd  zmm26, zmm26, zmm17
    vmulpd  zmm27, zmm27, zmm19
    vmulpd  zmm28, zmm28, zmm21
    vfmaddsub231pd zmm26, zmm23, zmm16
    vfmaddsub231pd zmm27, zmm24, zmm18
    vfmaddsub231pd zmm28, zmm25, zmm20

    vaddpd  zmm1, zmm0, zmm7
    vsubpd  zmm2, zmm0, zmm7
    vaddpd  zmm3, zmm6, zmm8
    vsubpd  zmm4, zmm6, zmm8
    vaddpd  zmm0, zmm1, zmm3
    vsubpd  zmm1, zmm1, zmm3
    vpermilpd zmm4, zmm4, 0x55
    vxorpd  zmm4, zmm4, zmm30
    vaddpd  zmm5, zmm2, zmm4
    vsubpd  zmm6, zmm2, zmm4

    vaddpd  zmm23, zmm22, zmm27
    vsubpd  zmm24, zmm22, zmm27
    vaddpd  zmm25, zmm26, zmm28
    vsubpd  zmm29, zmm26, zmm28
    vaddpd  zmm22, zmm23, zmm25
    vsubpd  zmm23, zmm23, zmm25
    vpermilpd zmm29, zmm29, 0x55
    vxorpd  zmm29, zmm29, zmm30
    vaddpd  zmm27, zmm24, zmm29
    vsubpd  zmm28, zmm24, zmm29

    vmovupd [r12], zmm0
    vmovupd [r12 + 64], zmm5
    vmovupd [r12 + 128], zmm1
    vmovupd [r12 + 192], zmm6
    vmovupd [r12 + 256], zmm22
    vmovupd [r12 + 320], zmm27
    vmovupd [r12 + 384], zmm23
    vmovupd [r12 + 448], zmm28

    add     rdi, 128
    add     rsi, 128
    add     rdx, 128
    add     rcx, 128
    add     r12, 512
    dec     rbx
    jnz     .Lm4_mid_k2

    add     qword ptr [rsp + 32], 192
    mov     rbp, 16
    mov     rax, [rsp + 16]
    mov     rdx, [rsp + 24]
    mov     [rsp + 16], rdx
    mov     [rsp + 24], rax
    jmp     .Lradix4_stage_check

# ---- Fused radix-16 stages (64 <= n <= 1024, m = 4, 64, ...) --------------
.Lradix16_check:
    mov     r8, [rsp + 8]
    mov     rax, rbp
    shl     rax, 4                      # 16 * m
    cmp     rax, r8
    ja      .Lradix4_stage_check
    sete    byte ptr [rsp + 88]

    mov     [rsp + 64], rbp             # save m
    mov     r10, r8                     # n
    # step_bytes = (n / 16) * 16 = n (since elem size is 16 bytes!)
    mov     [rsp + 48], r10
    mov     r11, rbp
    shl     r11, 4                      # m_bytes = m * 16
    mov     [rsp + 56], r11

    mov     rax, r8
    mov     rcx, rbp
    tzcnt   rcx, rcx
    add     rcx, 4
    shr     rax, cl                     # kB_cnt = n / (16 * m)
    mov     [rsp + 40], rax

    mov     rax, [rsp + 32]
    mov     [rsp + 80], rax             # twA1 = twp
    lea     rcx, [r11 + r11 * 2]        # 3 * m_bytes
    add     rax, rcx
    mov     [rsp + 72], rax             # twB1 = twp + 3 * m_bytes

    mov     rax, [rsp + 16]
    mov     [rsp + 120], rax            # in_base
    mov     rax, [rsp + 24]
    mov     [rsp + 112], rax            # out_base

.Lradix16_k:
    mov     QWORD PTR [rsp + 104], 0    # jb = 0

.p2align 4
.Lradix16_j:
    mov     rbx, [rsp + 104]            # jb
    mov     rbp, [rsp + 56]             # m_bytes
    mov     r10, [rsp + 48]             # step_bytes (= n)
    lea     r11, [r10 + r10 * 2]        # 3 * step_bytes

    mov     rdi, [rsp + 120]
    add     rdi, rbx
    lea     rsi, [rdi + r10 * 4]
    lea     rdx, [rsi + r10 * 4]
    lea     rcx, [rdx + r10 * 4]

    mov     rax, [rsp + 80]             # twA1
    add     rax, rbx
    LOAD_TW_PD zmm16, zmm17, rax
    add     rax, rbp
    LOAD_TW_PD zmm18, zmm19, rax
    add     rax, rbp
    LOAD_TW_PD zmm20, zmm21, rax

    vmovupd zmm0, [rdi]
    vmovupd zmm1, [rsi]
    vmovupd zmm2, [rdx]
    vmovupd zmm3, [rcx]
    R4_BF_PD zmm0, zmm1, zmm2, zmm3

    vmovupd zmm4, [rdi + r10]
    vmovupd zmm5, [rsi + r10]
    vmovupd zmm6, [rdx + r10]
    vmovupd zmm7, [rcx + r10]
    R4_BF_PD zmm4, zmm5, zmm6, zmm7

    vmovupd zmm8,  [rdi + r10 * 2]
    vmovupd zmm9,  [rsi + r10 * 2]
    vmovupd zmm10, [rdx + r10 * 2]
    vmovupd zmm11, [rcx + r10 * 2]
    R4_BF_PD zmm8, zmm9, zmm10, zmm11

    vmovupd zmm12, [rdi + r11]
    vmovupd zmm13, [rsi + r11]
    vmovupd zmm14, [rdx + r11]
    vmovupd zmm15, [rcx + r11]
    R4_BF_PD zmm12, zmm13, zmm14, zmm15

    mov     r12, [rsp + 112]
    add     r12, rbx
    lea     r13, [r12 + rbp * 4]
    lea     r14, [r13 + rbp * 4]
    lea     r15, [r14 + rbp * 4]

    mov     rax, [rsp + 72]
    add     rax, rbx
    lea     r8, [rax + rbp * 4]
    lea     r9, [r8 + rbp * 4]

    cmp     byte ptr [rsp + 88], 0
    jne     .Lradix16_stageB_final

    LOAD_TW_PD zmm16, zmm17, rax
    LOAD_TW_PD zmm18, zmm19, r8
    LOAD_TW_PD zmm20, zmm21, r9
    R4_BF_STORE_PD zmm0, zmm4, zmm8, zmm12, r12, r13, r14, r15, 0

    add     rax, rbp
    add     r8, rbp
    add     r9, rbp
    add     r12, rbp
    add     r13, rbp
    add     r14, rbp
    add     r15, rbp
    LOAD_TW_PD zmm16, zmm17, rax
    LOAD_TW_PD zmm18, zmm19, r8
    LOAD_TW_PD zmm20, zmm21, r9
    R4_BF_STORE_PD zmm1, zmm5, zmm9, zmm13, r12, r13, r14, r15, 0

    add     rax, rbp
    add     r8, rbp
    add     r9, rbp
    add     r12, rbp
    add     r13, rbp
    add     r14, rbp
    add     r15, rbp
    LOAD_TW_PD zmm16, zmm17, rax
    LOAD_TW_PD zmm18, zmm19, r8
    LOAD_TW_PD zmm20, zmm21, r9
    R4_BF_STORE_PD zmm2, zmm6, zmm10, zmm14, r12, r13, r14, r15, 0

    add     rax, rbp
    add     r8, rbp
    add     r9, rbp
    add     r12, rbp
    add     r13, rbp
    add     r14, rbp
    add     r15, rbp
    LOAD_TW_PD zmm16, zmm17, rax
    LOAD_TW_PD zmm18, zmm19, r8
    LOAD_TW_PD zmm20, zmm21, r9
    R4_BF_STORE_PD zmm3, zmm7, zmm11, zmm15, r12, r13, r14, r15, 0
    jmp     .Lradix16_j_next

.Lradix16_stageB_final:
    LOAD_TW_PD zmm16, zmm17, rax
    LOAD_TW_PD zmm18, zmm19, r8
    LOAD_TW_PD zmm20, zmm21, r9
    R4_BF_STORE_PD zmm0, zmm4, zmm8, zmm12, r12, r13, r14, r15, 1

    add     rax, rbp
    add     r8, rbp
    add     r9, rbp
    add     r12, rbp
    add     r13, rbp
    add     r14, rbp
    add     r15, rbp
    LOAD_TW_PD zmm16, zmm17, rax
    LOAD_TW_PD zmm18, zmm19, r8
    LOAD_TW_PD zmm20, zmm21, r9
    R4_BF_STORE_PD zmm1, zmm5, zmm9, zmm13, r12, r13, r14, r15, 1

    add     rax, rbp
    add     r8, rbp
    add     r9, rbp
    add     r12, rbp
    add     r13, rbp
    add     r14, rbp
    add     r15, rbp
    LOAD_TW_PD zmm16, zmm17, rax
    LOAD_TW_PD zmm18, zmm19, r8
    LOAD_TW_PD zmm20, zmm21, r9
    R4_BF_STORE_PD zmm2, zmm6, zmm10, zmm14, r12, r13, r14, r15, 1

    add     rax, rbp
    add     r8, rbp
    add     r9, rbp
    add     r12, rbp
    add     r13, rbp
    add     r14, rbp
    add     r15, rbp
    LOAD_TW_PD zmm16, zmm17, rax
    LOAD_TW_PD zmm18, zmm19, r8
    LOAD_TW_PD zmm20, zmm21, r9
    R4_BF_STORE_PD zmm3, zmm7, zmm11, zmm15, r12, r13, r14, r15, 1

.Lradix16_j_next:
    add     rbx, 64
    mov     [rsp + 104], rbx
    cmp     rbx, rbp
    jb      .Lradix16_j

    add     [rsp + 120], rbp
    mov     rax, rbp
    shl     rax, 4
    add     [rsp + 112], rax
    dec     QWORD PTR [rsp + 40]
    jnz     .Lradix16_k

    cmp     byte ptr [rsp + 88], 0
    jne     .Ldone

    mov     rbp, [rsp + 56]
    mov     rax, rbp
    shl     rax, 4
    sub     rax, rbp                    # 15 * m_bytes
    add     [rsp + 32], rax
    mov     rbp, [rsp + 64]
    shl     rbp, 4
    mov     rax, [rsp + 16]
    mov     rdx, [rsp + 24]
    mov     [rsp + 16], rdx
    mov     [rsp + 24], rax
    jmp     .Lradix16_check

# ---- Remaining radix-4 stages (m >= 16, while 4 * m <= n) -----------------
.Lradix4_stage_check:
    mov     r8, [rsp + 8]
    lea     rax, [rbp * 4]
    cmp     rax, r8
    ja      .Lcheck_radix2
    je      .Lradix4_final_stage

    mov     r10, r8
    shl     r10, 2                      # quarter_bytes = n * 4
    mov     r11, rbp
    shl     r11, 4                      # m_bytes = m * 16
    mov     [rsp + 48], r10
    mov     [rsp + 56], r11

    mov     rdi, [rsp + 16]
    lea     rax, [rdi + r10]
    mov     [rsp + 40], rax
    mov     r12, [rsp + 24]

.Lradix4_mid_k:
    mov     r10, [rsp + 48]
    mov     r11, [rsp + 56]
    lea     rsi, [rdi + r10]
    lea     rdx, [rsi + r10]
    lea     rcx, [rdx + r10]
    lea     r13, [r12 + r11]
    lea     r14, [r13 + r11]
    lea     r15, [r14 + r11]
    mov     rax, [rsp + 32]
    lea     r8, [rax + r11]
    lea     r9, [r8 + r11]
    mov     rbx, rbp
    shr     rbx, 3

.p2align 4
.Lradix4_mid_j:
    vmovupd zmm0, [rdi]
    vmovupd zmm1, [rsi]
    vmovupd zmm2, [rdx]
    vmovupd zmm3, [rcx]
    vmovupd zmm16, [rdi + 64]
    vmovupd zmm17, [rsi + 64]
    vmovupd zmm18, [rdx + 64]
    vmovupd zmm19, [rcx + 64]

    vmovupd zmm4, [rax]
    vmovupd zmm20, [rax + 64]
    vmovddup zmm5, zmm4
    vpermilpd zmm4, zmm4, 0xFF
    vpermilpd zmm6, zmm1, 0x55
    vmovddup zmm21, zmm20
    vpermilpd zmm20, zmm20, 0xFF
    vpermilpd zmm22, zmm17, 0x55
    vmulpd  zmm6, zmm6, zmm4
    vmulpd  zmm22, zmm22, zmm20
    vfmaddsub231pd zmm6, zmm1, zmm5
    vfmaddsub231pd zmm22, zmm17, zmm21

    vmovupd zmm4, [r8]
    vmovupd zmm20, [r8 + 64]
    vmovddup zmm5, zmm4
    vpermilpd zmm4, zmm4, 0xFF
    vpermilpd zmm7, zmm2, 0x55
    vmovddup zmm21, zmm20
    vpermilpd zmm20, zmm20, 0xFF
    vpermilpd zmm23, zmm18, 0x55
    vmulpd  zmm7, zmm7, zmm4
    vmulpd  zmm23, zmm23, zmm20
    vfmaddsub231pd zmm7, zmm2, zmm5
    vfmaddsub231pd zmm23, zmm18, zmm21

    vmovupd zmm4, [r9]
    vmovupd zmm20, [r9 + 64]
    vmovddup zmm5, zmm4
    vpermilpd zmm4, zmm4, 0xFF
    vpermilpd zmm8, zmm3, 0x55
    vmovddup zmm21, zmm20
    vpermilpd zmm20, zmm20, 0xFF
    vpermilpd zmm24, zmm19, 0x55
    vmulpd  zmm8, zmm8, zmm4
    vmulpd  zmm24, zmm24, zmm20
    vfmaddsub231pd zmm8, zmm3, zmm5
    vfmaddsub231pd zmm24, zmm19, zmm21

    vaddpd  zmm1, zmm0, zmm7
    vsubpd  zmm2, zmm0, zmm7
    vaddpd  zmm3, zmm6, zmm8
    vsubpd  zmm4, zmm6, zmm8
    vaddpd  zmm17, zmm16, zmm23
    vsubpd  zmm18, zmm16, zmm23
    vaddpd  zmm19, zmm22, zmm24
    vsubpd  zmm20, zmm22, zmm24

    vaddpd  zmm0, zmm1, zmm3
    vsubpd  zmm1, zmm1, zmm3
    vpermilpd zmm4, zmm4, 0x55
    vxorpd  zmm4, zmm4, zmm30
    vaddpd  zmm5, zmm2, zmm4
    vsubpd  zmm6, zmm2, zmm4

    vaddpd  zmm16, zmm17, zmm19
    vsubpd  zmm17, zmm17, zmm19
    vpermilpd zmm20, zmm20, 0x55
    vxorpd  zmm20, zmm20, zmm30
    vaddpd  zmm21, zmm18, zmm20
    vsubpd  zmm22, zmm18, zmm20

    vmovupd [r12], zmm0
    vmovupd [r13], zmm5
    vmovupd [r14], zmm1
    vmovupd [r15], zmm6
    vmovupd [r12 + 64], zmm16
    vmovupd [r13 + 64], zmm21
    vmovupd [r14 + 64], zmm17
    vmovupd [r15 + 64], zmm22

    add     rdi, 128
    add     rsi, 128
    add     rdx, 128
    add     rcx, 128
    add     r12, 128
    add     r13, 128
    add     r14, 128
    add     r15, 128
    add     rax, 128
    add     r8, 128
    add     r9, 128
    dec     rbx
    jnz     .Lradix4_mid_j

    mov     r12, r15
    cmp     rdi, [rsp + 40]
    jb      .Lradix4_mid_k

    mov     r11, [rsp + 56]
    lea     r10, [r11 + r11 * 2]
    add     [rsp + 32], r10
    shl     rbp, 2
    mov     rax, [rsp + 16]
    mov     rdx, [rsp + 24]
    mov     [rsp + 16], rdx
    mov     [rsp + 24], rax
    jmp     .Lradix4_stage_check

# ---- Final radix-4 stage for n == 16 (m == 4) -----------------------------
.Ln16_radix4_final:
    mov     rdi, [rsp + 16]
    mov     r12, [rsp + 24]
    mov     rax, [rsp + 32]

    vmovupd zmm0, [rdi]
    vmovupd zmm1, [rdi + 64]
    vmovupd zmm2, [rdi + 128]
    vmovupd zmm3, [rdi + 192]

    vmovupd zmm4, [rax]
    vmovddup zmm5, zmm4
    vpermilpd zmm4, zmm4, 0xFF
    vpermilpd zmm6, zmm1, 0x55
    vmulpd  zmm6, zmm6, zmm4
    vfmaddsub231pd zmm6, zmm1, zmm5

    vmovupd zmm4, [rax + 64]
    vmovddup zmm5, zmm4
    vpermilpd zmm4, zmm4, 0xFF
    vpermilpd zmm7, zmm2, 0x55
    vmulpd  zmm7, zmm7, zmm4
    vfmaddsub231pd zmm7, zmm2, zmm5

    vmovupd zmm4, [rax + 128]
    vmovddup zmm5, zmm4
    vpermilpd zmm4, zmm4, 0xFF
    vpermilpd zmm8, zmm3, 0x55
    vmulpd  zmm8, zmm8, zmm4
    vfmaddsub231pd zmm8, zmm3, zmm5

    vaddpd  zmm1, zmm0, zmm7
    vsubpd  zmm2, zmm0, zmm7
    vaddpd  zmm3, zmm6, zmm8
    vsubpd  zmm4, zmm6, zmm8

    vaddpd  zmm0, zmm1, zmm3
    vsubpd  zmm1, zmm1, zmm3
    vpermilpd zmm4, zmm4, 0x55
    vxorpd  zmm4, zmm4, zmm30
    vaddpd  zmm5, zmm2, zmm4
    vsubpd  zmm6, zmm2, zmm4

    vmulpd  zmm0, zmm0, zmm31
    vmulpd  zmm5, zmm5, zmm31
    vmulpd  zmm1, zmm1, zmm31
    vmulpd  zmm6, zmm6, zmm31

    vmovupd [r12], zmm0
    vmovupd [r12 + 64], zmm5
    vmovupd [r12 + 128], zmm1
    vmovupd [r12 + 192], zmm6
    jmp     .Ldone

# ---- Final radix-4 stage (m >= 16, 4*m == n) ------------------------------
.Lradix4_final_stage:
    mov     r11, rbp
    shl     r11, 4
    mov     rdi, [rsp + 16]
    lea     rsi, [rdi + r11]
    lea     rdx, [rsi + r11]
    lea     rcx, [rdx + r11]

    mov     r12, [rsp + 24]
    lea     r13, [r12 + r11]
    lea     r14, [r13 + r11]
    lea     r15, [r14 + r11]

    mov     rax, [rsp + 32]
    lea     r8, [rax + r11]
    lea     r9, [r8 + r11]
    mov     rbx, rbp
    shr     rbx, 3

.p2align 4
.Lradix4_final_j:
    vmovupd zmm0, [rdi]
    vmovupd zmm1, [rsi]
    vmovupd zmm2, [rdx]
    vmovupd zmm3, [rcx]
    vmovupd zmm16, [rdi + 64]
    vmovupd zmm17, [rsi + 64]
    vmovupd zmm18, [rdx + 64]
    vmovupd zmm19, [rcx + 64]

    vmovupd zmm4, [rax]
    vmovupd zmm20, [rax + 64]
    vmovddup zmm5, zmm4
    vpermilpd zmm4, zmm4, 0xFF
    vpermilpd zmm6, zmm1, 0x55
    vmovddup zmm21, zmm20
    vpermilpd zmm20, zmm20, 0xFF
    vpermilpd zmm22, zmm17, 0x55
    vmulpd  zmm6, zmm6, zmm4
    vmulpd  zmm22, zmm22, zmm20
    vfmaddsub231pd zmm6, zmm1, zmm5
    vfmaddsub231pd zmm22, zmm17, zmm21

    vmovupd zmm4, [r8]
    vmovupd zmm20, [r8 + 64]
    vmovddup zmm5, zmm4
    vpermilpd zmm4, zmm4, 0xFF
    vpermilpd zmm7, zmm2, 0x55
    vmovddup zmm21, zmm20
    vpermilpd zmm20, zmm20, 0xFF
    vpermilpd zmm23, zmm18, 0x55
    vmulpd  zmm7, zmm7, zmm4
    vmulpd  zmm23, zmm23, zmm20
    vfmaddsub231pd zmm7, zmm2, zmm5
    vfmaddsub231pd zmm23, zmm18, zmm21

    vmovupd zmm4, [r9]
    vmovupd zmm20, [r9 + 64]
    vmovddup zmm5, zmm4
    vpermilpd zmm4, zmm4, 0xFF
    vpermilpd zmm8, zmm3, 0x55
    vmovddup zmm21, zmm20
    vpermilpd zmm20, zmm20, 0xFF
    vpermilpd zmm24, zmm19, 0x55
    vmulpd  zmm8, zmm8, zmm4
    vmulpd  zmm24, zmm24, zmm20
    vfmaddsub231pd zmm8, zmm3, zmm5
    vfmaddsub231pd zmm24, zmm19, zmm21

    vaddpd  zmm1, zmm0, zmm7
    vsubpd  zmm2, zmm0, zmm7
    vaddpd  zmm3, zmm6, zmm8
    vsubpd  zmm4, zmm6, zmm8
    vaddpd  zmm17, zmm16, zmm23
    vsubpd  zmm18, zmm16, zmm23
    vaddpd  zmm19, zmm22, zmm24
    vsubpd  zmm20, zmm22, zmm24

    vaddpd  zmm0, zmm1, zmm3
    vsubpd  zmm1, zmm1, zmm3
    vpermilpd zmm4, zmm4, 0x55
    vxorpd  zmm4, zmm4, zmm30
    vaddpd  zmm5, zmm2, zmm4
    vsubpd  zmm6, zmm2, zmm4

    vaddpd  zmm16, zmm17, zmm19
    vsubpd  zmm17, zmm17, zmm19
    vpermilpd zmm20, zmm20, 0x55
    vxorpd  zmm20, zmm20, zmm30
    vaddpd  zmm21, zmm18, zmm20
    vsubpd  zmm22, zmm18, zmm20

    vmulpd  zmm0, zmm0, zmm31
    vmulpd  zmm5, zmm5, zmm31
    vmulpd  zmm1, zmm1, zmm31
    vmulpd  zmm6, zmm6, zmm31
    vmulpd  zmm16, zmm16, zmm31
    vmulpd  zmm21, zmm21, zmm31
    vmulpd  zmm17, zmm17, zmm31
    vmulpd  zmm22, zmm22, zmm31

    vmovupd [r12], zmm0
    vmovupd [r13], zmm5
    vmovupd [r14], zmm1
    vmovupd [r15], zmm6
    vmovupd [r12 + 64], zmm16
    vmovupd [r13 + 64], zmm21
    vmovupd [r14 + 64], zmm17
    vmovupd [r15 + 64], zmm22

    add     rdi, 128
    add     rsi, 128
    add     rdx, 128
    add     rcx, 128
    add     r12, 128
    add     r13, 128
    add     r14, 128
    add     r15, 128
    add     rax, 128
    add     r8, 128
    add     r9, 128
    dec     rbx
    jnz     .Lradix4_final_j
    jmp     .Ldone

# ---- Trailing radix-2 stage for n == 8 (m == 4) ---------------------------
.Ln8_radix2:
    mov     rdi, [rsp + 16]
    mov     r12, [rsp + 24]
    mov     rax, [rsp + 32]
    vmovupd zmm0, [rdi]
    vmovupd zmm1, [rdi + 64]
    vmovupd zmm4, [rax]
    vmovddup zmm5, zmm4
    vpermilpd zmm4, zmm4, 0xFF
    vpermilpd zmm6, zmm1, 0x55
    vmulpd  zmm6, zmm6, zmm4
    vfmaddsub231pd zmm6, zmm1, zmm5
    vaddpd  zmm2, zmm0, zmm6
    vsubpd  zmm3, zmm0, zmm6
    vmulpd  zmm2, zmm2, zmm31
    vmulpd  zmm3, zmm3, zmm31
    vmovupd [r12], zmm2
    vmovupd [r12 + 64], zmm3
    jmp     .Ldone

# ---- Optional trailing radix-2 stage (m == n / 2 >= 16) -------------------
.Lcheck_radix2:
    cmp     rbp, [rsp + 8]
    jae     .Ldone

    mov     r11, rbp
    shl     r11, 4
    mov     rdi, [rsp + 16]
    lea     rsi, [rdi + r11]
    mov     r12, [rsp + 24]
    lea     r13, [r12 + r11]
    mov     rax, [rsp + 32]
    mov     rbx, rbp
    shr     rbx, 3

.p2align 4
.Lradix2_j:
    vmovupd zmm0, [rdi]
    vmovupd zmm1, [rsi]
    vmovupd zmm4, [rax]
    vmovupd zmm16, [rdi + 64]
    vmovupd zmm17, [rsi + 64]
    vmovupd zmm20, [rax + 64]

    vmovddup zmm5, zmm4
    vpermilpd zmm4, zmm4, 0xFF
    vpermilpd zmm6, zmm1, 0x55
    vmovddup zmm21, zmm20
    vpermilpd zmm20, zmm20, 0xFF
    vpermilpd zmm22, zmm17, 0x55
    vmulpd  zmm6, zmm6, zmm4
    vmulpd  zmm22, zmm22, zmm20
    vfmaddsub231pd zmm6, zmm1, zmm5
    vfmaddsub231pd zmm22, zmm17, zmm21

    vaddpd  zmm2, zmm0, zmm6
    vsubpd  zmm3, zmm0, zmm6
    vaddpd  zmm18, zmm16, zmm22
    vsubpd  zmm19, zmm16, zmm22
    vmulpd  zmm2, zmm2, zmm31
    vmulpd  zmm3, zmm3, zmm31
    vmulpd  zmm18, zmm18, zmm31
    vmulpd  zmm19, zmm19, zmm31
    vmovupd [r12], zmm2
    vmovupd [r13], zmm3
    vmovupd [r12 + 64], zmm18
    vmovupd [r13 + 64], zmm19

    add     rdi, 128
    add     rsi, 128
    add     r12, 128
    add     r13, 128
    add     rax, 128
    dec     rbx
    jnz     .Lradix2_j

.Ldone:
    xor     eax, eax
    jmp     .Lepilogue

.Ldecline:
    mov     rax, -1

.Lepilogue:
    vzeroupper
    add     rsp, 136
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

.size fft_inexact_c128, .-fft_inexact_c128
.section .note.GNU-stack,"",@progbits
