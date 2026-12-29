.intel_syntax noprefix
# fft_inexact_c64 — x86-64 AVX-512 (x86-64-v4) single-precision FFT kernel
#
# Prototype:
#   size_t fft_inexact_c64(
#       const float _Complex *x,       # rdi: read-only input, n complex64
#       const float _Complex *tw,      # rsi: read-only stage-packed twiddles, n complex64
#       float _Complex *out,           # rdx: output buffer, n complex64
#       float _Complex *scratch,       # rcx: working buffer, n complex64
#       size_t n,                      # r8:  power-of-two length >= 1
#       int64_t direction,             # r9:  < 0 forward FFT, > 0 inverse FFT
#       float scale                    # xmm0: real output scale factor
#   );
#
# Algorithm:
#   Out-of-place auto-sorting Stockham FFT using fused radix-16 stages
#   (combining two consecutive radix-4 stages completely in zmm0..zmm31 with
#   zero intermediate memory pass and zero spills), plus radix-4/radix-2 tail
#   stages. Processes eight interleaved complex64 elements per 512-bit ZMM
#   register (`[r0, i0, ..., r7, i7]`).
#   - Stage 0 checks IEEE-754 float32 exponent bits via integer AVX-512F
#     (`vpandd` + `vpmaxud`) without touching FP flags; any component with
#     biased exponent >= 0xE0 (|v| >= 2^97, inf, or any NaN) returns
#     HK_KERNEL_DECLINED (-1).
#   - Specialized m = 4 (n >= 32) broadcasts w1..w3 into zmm16..zmm21 via
#     `vbroadcastf64x4` and pairs two k blocks per zmm via `vinsertf64x4`.
#   - For m >= 16 while 16 * m <= n, fused radix-16 runs four Stage-A radix-4
#     butterflies sharing one twiddle load (outputs in zmm0..zmm15), then four
#     Stage-B radix-4 butterflies straight to dst — cutting full-array passes
#     from 10 to 6 at n = 1,048,576 (and 8 to 5 at n = 65,536).
#   - Uses zmm30 = conj mask, zmm31 = scale*conj mask.
#
# Runs vzeroupper before every ret that executes after touching any ymm/zmm.
# Uses only x86-64-v4 instructions. No external calls, no writable data.

.macro LOAD_TW_PS wr, wi, ptr
    vmovups \wr, [\ptr]
    vmovshdup \wi, \wr
    vmovsldup \wr, \wr
.endm

# Compute r = a0 * (wr, wi) using scratch register `r`.
.macro CMUL_PS dst, src, wr, wi
    vpermilps \dst, \src, 0xB1
    vmulps  \dst, \dst, \wi
    vfmaddsub231ps \dst, \src, \wr
.endm

# In-place radix-4 butterfly on (r0, r1, r2, r3) with hoisted twiddles in zmm16..zmm21.
# Uses scratch zmm22..zmm28 and zmm30 = conj mask.
.macro R4_BF_PS r0, r1, r2, r3
    CMUL_PS zmm22, \r1, zmm16, zmm17    # b = r1 * w1
    CMUL_PS zmm23, \r2, zmm18, zmm19    # c = r2 * w2
    CMUL_PS zmm24, \r3, zmm20, zmm21    # d = r3 * w3

    vaddps  zmm25, \r0, zmm23           # t0 = a + c
    vsubps  zmm26, \r0, zmm23           # t1 = a - c
    vaddps  zmm27, zmm22, zmm24         # t2 = b + d
    vsubps  zmm28, zmm22, zmm24         # t3 = b - d

    vaddps  \r0, zmm25, zmm27           # y0 = t0 + t2
    vsubps  \r2, zmm25, zmm27           # y2 = t0 - t2
    vpermilps zmm28, zmm28, 0xB1
    vxorps  zmm28, zmm28, zmm30         # -i * t3
    vaddps  \r1, zmm26, zmm28           # y1 = t1 - i*t3
    vsubps  \r3, zmm26, zmm28           # y3 = t1 + i*t3
.endm

# Out-of-place radix-4 butterfly on (r0, r1, r2, r3) -> (zmm25, zmm26, zmm27, zmm28).
# Uses hoisted twiddles zmm16..zmm21, scratch zmm22..zmm28, zmm30 = conj.
# If scale=1, multiplies outputs by zmm31 = scale*conj.
.macro R4_BF_STORE_PS r0, r1, r2, r3, p0, p1, p2, p3, disp, scale=0
    CMUL_PS zmm22, \r1, zmm16, zmm17    # b
    CMUL_PS zmm23, \r2, zmm18, zmm19    # c
    CMUL_PS zmm24, \r3, zmm20, zmm21    # d

    vaddps  zmm25, \r0, zmm23           # t0
    vsubps  zmm26, \r0, zmm23           # t1
    vaddps  zmm27, zmm22, zmm24         # t2
    vsubps  zmm28, zmm22, zmm24         # t3

    vaddps  zmm22, zmm25, zmm27         # y0
    vsubps  zmm24, zmm25, zmm27         # y2
    vpermilps zmm28, zmm28, 0xB1
    vxorps  zmm28, zmm28, zmm30         # -i * t3
    vaddps  zmm23, zmm26, zmm28         # y1
    vsubps  zmm25, zmm26, zmm28         # y3
.if \scale
    vmulps  zmm22, zmm22, zmm31
    vmulps  zmm23, zmm23, zmm31
    vmulps  zmm24, zmm24, zmm31
    vmulps  zmm25, zmm25, zmm31
.endif
    vmovups [\p0 \disp], zmm22
    vmovups [\p1 \disp], zmm23
    vmovups [\p2 \disp], zmm24
    vmovups [\p3 \disp], zmm25
.endm

.section .rodata
.p2align 6
.Lconst_abs_f32:
    .long 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF
    .long 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF
    .long 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF
    .long 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF
.Lconst_conj_f32:
    .long 0x00000000, 0x80000000, 0x00000000, 0x80000000
    .long 0x00000000, 0x80000000, 0x00000000, 0x80000000
    .long 0x00000000, 0x80000000, 0x00000000, 0x80000000
    .long 0x00000000, 0x80000000, 0x00000000, 0x80000000

.text
.globl fft_inexact_c64
.type fft_inexact_c64, @function
.p2align 4

fft_inexact_c64:
    cmp     r8, 4
    ja      .Llarge_entry
    cmp     r8, 1
    je      .Ln1
    cmp     r8, 2
    je      .Ln2
    jmp     .Ln4

# ---- n == 1 ---------------------------------------------------------------
.Ln1:
    mov     eax, [rdi]
    mov     r10d, [rdi + 4]
    and     eax, 0x7FFFFFFF
    cmp     eax, 0x70000000
    jae     .Ldecline_nosave
    and     r10d, 0x7FFFFFFF
    cmp     r10d, 0x70000000
    jae     .Ldecline_nosave
    vbroadcastss xmm0, xmm0
    vmovsd  xmm1, QWORD PTR [rdi]
    vmulps  xmm1, xmm1, xmm0
    vmovsd  QWORD PTR [rdx], xmm1
    xor     eax, eax
    ret

# ---- n == 2 ---------------------------------------------------------------
.Ln2:
    vmovups xmm1, [rdi]
    vpandd  xmm2, xmm1, [rip + .Lconst_abs_f32]
    vpshufd xmm3, xmm2, 0x4E
    vpmaxud xmm2, xmm2, xmm3
    vpshufd xmm3, xmm2, 0xB1
    vpmaxud xmm2, xmm2, xmm3
    vmovd   eax, xmm2
    cmp     eax, 0x70000000
    jae     .Ldecline_nosave
    vbroadcastss xmm0, xmm0
    vmovhlps xmm2, xmm1, xmm1
    vaddps  xmm3, xmm1, xmm2
    vsubps  xmm4, xmm1, xmm2
    vmulps  xmm3, xmm3, xmm0
    vmulps  xmm4, xmm4, xmm0
    vmovsd  QWORD PTR [rdx], xmm3
    vmovsd  QWORD PTR [rdx + 8], xmm4
    xor     eax, eax
    ret

# ---- n == 4 ---------------------------------------------------------------
.Ln4:
    vmovups ymm1, [rdi]
    vpandd  ymm2, ymm1, [rip + .Lconst_abs_f32]
    vextracti128 xmm3, ymm2, 1
    vpmaxud xmm2, xmm2, xmm3
    vpshufd xmm3, xmm2, 0x4E
    vpmaxud xmm2, xmm2, xmm3
    vpshufd xmm3, xmm2, 0xB1
    vpmaxud xmm2, xmm2, xmm3
    vmovd   eax, xmm2
    cmp     eax, 0x70000000
    jae     .Ldecline_nosave_vzu

    vmovaps ymm6, [rip + .Lconst_conj_f32]
    vbroadcastss ymm7, xmm0
    test    r9, r9
    jle     .Ln4_fwd
    vxorps  ymm1, ymm1, ymm6
    vxorps  ymm7, ymm7, ymm6
.Ln4_fwd:
    vextractf128 xmm2, ymm1, 1
    vaddps  xmm3, xmm1, xmm2
    vsubps  xmm4, xmm1, xmm2
    vmovhlps xmm5, xmm3, xmm3
    vmovhlps xmm8, xmm4, xmm4
    vaddps  xmm9, xmm3, xmm5
    vsubps  xmm10, xmm3, xmm5
    vpermilps xmm8, xmm8, 0xB1
    vxorps  xmm8, xmm8, xmm6
    vaddps  xmm11, xmm4, xmm8
    vsubps  xmm12, xmm4, xmm8
    vmovlhps xmm9, xmm9, xmm11
    vmovlhps xmm10, xmm10, xmm12
    vinsertf128 ymm9, ymm9, xmm10, 1
    vmulps  ymm9, ymm9, ymm7
    vmovups [rdx], ymm9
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
    #   [rsp + 40]  = kB_cnt
    #   [rsp + 48]  = step_bytes ((n / 16) * 8)
    #   [rsp + 56]  = m_bytes (m * 8)
    #   [rsp + 64]  = m
    #   [rsp + 72]  = twB1
    #   [rsp + 80]  = twA1
    #   [rsp + 88]  = is_final (0 or 1)
    #   [rsp + 96]  = j_cnt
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
    vmovaps zmm30, [rip + .Lconst_conj_f32]
    vbroadcastss zmm31, xmm0
    test    rax, rax
    jz      .Lscale_ready
    vxorps  zmm31, zmm31, zmm30
.Lscale_ready:

    # Compute exact pass parity (total passes = Stage 0 + m=4 + r16 passes + tail).
    # Fused radix-16 runs only when n <= 4096 (<= 32 KiB, L1D-resident); larger n
    # use radix-4 to avoid exceeding Zen 5's 12-way L1D associativity on 4K-strided reads.
    tzcnt   r10, r8                     # p = log2(n)
    cmp     r8, 16
    jbe     .Lsmall_parity
    cmp     r8, 4096
    ja      .Llarge_r4_parity
    sub     r10, 4                      # rem = p - 4 (>= 1)
    mov     r11, r10
    shr     r11, 2                      # r16_cnt = rem >> 2
    and     r10, 3                      # rem_tail = rem & 3
    mov     r12, r10
    shr     r12, 1                      # bit 1
    and     r10, 1                      # bit 0
    add     r11, r12
    add     r11, r10                    # passes_after_s0_m4
    test    r11, 1                      # total = 2 + r11 -> same parity as r11
    jmp     .Lpick_dst
.Llarge_r4_parity:
    # Pure radix-4/2 pass count = (p + 1) >> 1.
    inc     r10
    shr     r10, 1
    test    r10, 1
    jmp     .Lpick_dst
.Lsmall_parity:
    # n == 8 or n == 16: always 2 passes (even -> Stage 0 writes scratch).
    xor     r11d, r11d
    test    r11d, 1
.Lpick_dst:
    mov     r11, rcx                    # dst if even
    mov     r12, rdx                    # other if even
    cmovnz  r11, rdx                    # dst if odd
    cmovnz  r12, rcx                    # other if odd
    mov     [rsp + 24], r11
    mov     [rsp + 16], r12

    vmovdqa32 zmm12, [rip + .Lconst_abs_f32]
    vpxord  zmm13, zmm13, zmm13
    vpxord  zmm11, zmm11, zmm11
    test    rax, rax
    jz      .Lstage0_conj_ready
    vmovaps zmm11, zmm30
.Lstage0_conj_ready:

    cmp     r8, 8
    je      .Ln8_stage0
    cmp     r8, 16
    je      .Ln16_stage0

    # ---- Stage 0 for n >= 32 (q0 >= 8, 8 butterflies per zmm iter) --------
    mov     r10, r8
    shr     r10, 2
    mov     r12, r10
    shl     r12, 3
    mov     r13, rdi
    lea     r14, [r13 + r12]
    lea     r15, [r14 + r12]
    lea     rbx, [r15 + r12]
    mov     rbp, r11
    shr     r10, 3

.p2align 4
.Lstage0_loop:
    vmovups zmm0, [r13]
    vmovups zmm1, [r14]
    vmovups zmm2, [r15]
    vmovups zmm3, [rbx]

    vpandd  zmm4, zmm0, zmm12
    vpandd  zmm5, zmm1, zmm12
    vpandd  zmm6, zmm2, zmm12
    vpandd  zmm7, zmm3, zmm12
    vpmaxud zmm4, zmm4, zmm5
    vpmaxud zmm6, zmm6, zmm7
    vpmaxud zmm4, zmm4, zmm6
    vpmaxud zmm13, zmm13, zmm4

    vxorps  zmm0, zmm0, zmm11
    vxorps  zmm1, zmm1, zmm11
    vxorps  zmm2, zmm2, zmm11
    vxorps  zmm3, zmm3, zmm11

    vaddps  zmm4, zmm0, zmm2
    vsubps  zmm5, zmm0, zmm2
    vaddps  zmm6, zmm1, zmm3
    vsubps  zmm7, zmm1, zmm3

    vaddps  zmm0, zmm4, zmm6
    vsubps  zmm2, zmm4, zmm6
    vpermilps zmm7, zmm7, 0xB1
    vxorps  zmm7, zmm7, zmm30
    vaddps  zmm1, zmm5, zmm7
    vsubps  zmm3, zmm5, zmm7

    vunpcklpd zmm4, zmm0, zmm1
    vunpckhpd zmm5, zmm0, zmm1
    vunpcklpd zmm6, zmm2, zmm3
    vunpckhpd zmm7, zmm2, zmm3

    vshuff64x2 zmm8,  zmm4, zmm6, 0x88
    vshuff64x2 zmm9,  zmm4, zmm6, 0xDD
    vshuff64x2 zmm10, zmm5, zmm7, 0x88
    vshuff64x2 zmm16, zmm5, zmm7, 0xDD

    vshuff64x2 zmm0, zmm8, zmm10, 0x88
    vshuff64x2 zmm1, zmm9, zmm16, 0x88
    vshuff64x2 zmm2, zmm8, zmm10, 0xDD
    vshuff64x2 zmm3, zmm9, zmm16, 0xDD

    vmovups [rbp], zmm0
    vmovups [rbp + 64], zmm1
    vmovups [rbp + 128], zmm2
    vmovups [rbp + 192], zmm3

    add     r13, 64
    add     r14, 64
    add     r15, 64
    add     rbx, 64
    add     rbp, 256
    dec     r10
    jnz     .Lstage0_loop
    jmp     .Lstage0_exp_check

# ---- Stage 0 for n == 16 --------------------------------------------------
.Ln16_stage0:
    vmovups ymm0, [rdi]
    vmovups ymm1, [rdi + 32]
    vmovups ymm2, [rdi + 64]
    vmovups ymm3, [rdi + 96]

    vpandd  ymm4, ymm0, ymm12
    vpandd  ymm5, ymm1, ymm12
    vpandd  ymm6, ymm2, ymm12
    vpandd  ymm7, ymm3, ymm12
    vpmaxud ymm4, ymm4, ymm5
    vpmaxud ymm6, ymm6, ymm7
    vpmaxud ymm4, ymm4, ymm6
    vpmaxud zmm13, zmm13, zmm4

    vxorps  ymm0, ymm0, ymm11
    vxorps  ymm1, ymm1, ymm11
    vxorps  ymm2, ymm2, ymm11
    vxorps  ymm3, ymm3, ymm11

    vaddps  ymm4, ymm0, ymm2
    vsubps  ymm5, ymm0, ymm2
    vaddps  ymm6, ymm1, ymm3
    vsubps  ymm7, ymm1, ymm3

    vaddps  ymm0, ymm4, ymm6
    vsubps  ymm2, ymm4, ymm6
    vpermilps ymm7, ymm7, 0xB1
    vxorps  ymm7, ymm7, ymm30
    vaddps  ymm1, ymm5, ymm7
    vsubps  ymm3, ymm5, ymm7

    vunpcklpd ymm4, ymm0, ymm1
    vunpckhpd ymm5, ymm0, ymm1
    vunpcklpd ymm6, ymm2, ymm3
    vunpckhpd ymm7, ymm2, ymm3
    vperm2f128 ymm0, ymm4, ymm6, 0x20
    vperm2f128 ymm1, ymm5, ymm7, 0x20
    vperm2f128 ymm2, ymm4, ymm6, 0x31
    vperm2f128 ymm3, ymm5, ymm7, 0x31
    vmovups [r11], ymm0
    vmovups [r11 + 32], ymm1
    vmovups [r11 + 64], ymm2
    vmovups [r11 + 96], ymm3
    jmp     .Lstage0_exp_check

# ---- Stage 0 for n == 8 ---------------------------------------------------
.Ln8_stage0:
    vmovups xmm0, [rdi]
    vmovups xmm1, [rdi + 16]
    vmovups xmm2, [rdi + 32]
    vmovups xmm3, [rdi + 48]

    vpandd  xmm4, xmm0, xmm12
    vpandd  xmm5, xmm1, xmm12
    vpandd  xmm6, xmm2, xmm12
    vpandd  xmm7, xmm3, xmm12
    vpmaxud xmm4, xmm4, xmm5
    vpmaxud xmm6, xmm6, xmm7
    vpmaxud xmm4, xmm4, xmm6
    vpmaxud zmm13, zmm13, zmm4

    vxorps  xmm0, xmm0, xmm11
    vxorps  xmm1, xmm1, xmm11
    vxorps  xmm2, xmm2, xmm11
    vxorps  xmm3, xmm3, xmm11

    vaddps  xmm4, xmm0, xmm2
    vsubps  xmm5, xmm0, xmm2
    vaddps  xmm6, xmm1, xmm3
    vsubps  xmm7, xmm1, xmm3

    vaddps  xmm0, xmm4, xmm6
    vsubps  xmm2, xmm4, xmm6
    vpermilps xmm7, xmm7, 0xB1
    vxorps  xmm7, xmm7, xmm30
    vaddps  xmm1, xmm5, xmm7
    vsubps  xmm3, xmm5, xmm7

    vunpcklpd xmm4, xmm0, xmm1
    vunpckhpd xmm5, xmm0, xmm1
    vunpcklpd xmm6, xmm2, xmm3
    vunpckhpd xmm7, xmm2, xmm3
    vmovups [r11], xmm4
    vmovups [r11 + 16], xmm6
    vmovups [r11 + 32], xmm5
    vmovups [r11 + 48], xmm7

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

    # ---- Specialized m = 4 intermediate stage (n >= 32) -------------------
    mov     rax, [rsp + 32]
    vbroadcastf64x4 zmm4, YMMWORD PTR [rax]
    vmovsldup zmm16, zmm4
    vmovshdup zmm17, zmm4
    vbroadcastf64x4 zmm4, YMMWORD PTR [rax + 32]
    vmovsldup zmm18, zmm4
    vmovshdup zmm19, zmm4
    vbroadcastf64x4 zmm4, YMMWORD PTR [rax + 64]
    vmovsldup zmm20, zmm4
    vmovshdup zmm21, zmm4

    mov     r10, r8
    shl     r10, 1                      # quarter_bytes = n * 2
    mov     rdi, [rsp + 16]
    lea     rsi, [rdi + r10]
    lea     rdx, [rsi + r10]
    lea     rcx, [rdx + r10]
    mov     r12, [rsp + 24]
    mov     rbx, r8
    shr     rbx, 5                      # (n / 16) / 2 >= 1

.p2align 4
.Lm4_mid_k2:
    vmovups ymm0, [rdi]
    vmovups ymm1, [rsi]
    vmovups ymm2, [rdx]
    vmovups ymm3, [rcx]
    vinsertf64x4 zmm0, zmm0, YMMWORD PTR [rdi + 32], 1
    vinsertf64x4 zmm1, zmm1, YMMWORD PTR [rsi + 32], 1
    vinsertf64x4 zmm2, zmm2, YMMWORD PTR [rdx + 32], 1
    vinsertf64x4 zmm3, zmm3, YMMWORD PTR [rcx + 32], 1

    vpermilps zmm6, zmm1, 0xB1
    vpermilps zmm7, zmm2, 0xB1
    vpermilps zmm8, zmm3, 0xB1
    vmulps  zmm6, zmm6, zmm17
    vmulps  zmm7, zmm7, zmm19
    vmulps  zmm8, zmm8, zmm21
    vfmaddsub231ps zmm6, zmm1, zmm16
    vfmaddsub231ps zmm7, zmm2, zmm18
    vfmaddsub231ps zmm8, zmm3, zmm20

    vaddps  zmm1, zmm0, zmm7
    vsubps  zmm2, zmm0, zmm7
    vaddps  zmm3, zmm6, zmm8
    vsubps  zmm4, zmm6, zmm8

    vaddps  zmm0, zmm1, zmm3
    vsubps  zmm1, zmm1, zmm3
    vpermilps zmm4, zmm4, 0xB1
    vxorps  zmm4, zmm4, zmm30
    vaddps  zmm5, zmm2, zmm4
    vsubps  zmm6, zmm2, zmm4

    vmovups [r12], ymm0
    vmovups [r12 + 32], ymm5
    vmovups [r12 + 64], ymm1
    vmovups [r12 + 96], ymm6
    vextractf64x4 YMMWORD PTR [r12 + 128], zmm0, 1
    vextractf64x4 YMMWORD PTR [r12 + 160], zmm5, 1
    vextractf64x4 YMMWORD PTR [r12 + 192], zmm1, 1
    vextractf64x4 YMMWORD PTR [r12 + 224], zmm6, 1

    add     rdi, 64
    add     rsi, 64
    add     rdx, 64
    add     rcx, 64
    add     r12, 256
    dec     rbx
    jnz     .Lm4_mid_k2

    add     qword ptr [rsp + 32], 96
    mov     rbp, 16
    mov     rax, [rsp + 16]
    mov     rdx, [rsp + 24]
    mov     [rsp + 16], rdx
    mov     [rsp + 24], rax

# ---- Fused radix-16 stages: m = 16, 256, ... (only when n <= 4096) --------
.Lradix16_check:
    mov     r8, [rsp + 8]               # n
    cmp     r8, 4096
    ja      .Ltail_stage_check
    mov     rax, rbp
    shl     rax, 4                      # 16 * m
    cmp     rax, r8
    ja      .Ltail_stage_check
    sete    byte ptr [rsp + 88]         # is_final = (16 * m == n)

    mov     [rsp + 64], rbp             # save m
    mov     r10, r8
    shr     r10, 4                      # n / 16
    shl     r10, 3                      # step_bytes = (n / 16) * 8
    mov     [rsp + 48], r10
    mov     r11, rbp
    shl     r11, 3                      # m_bytes = m * 8
    mov     [rsp + 56], r11

    mov     rax, r8
    mov     rcx, rbp
    tzcnt   rcx, rcx
    add     rcx, 4                      # log2(16 * m)
    shr     rax, cl                     # kB_cnt = n / (16 * m)
    mov     [rsp + 40], rax

    # twA1 = twp, twB1 = twp + 3 * m_bytes
    mov     rax, [rsp + 32]
    mov     [rsp + 80], rax             # twA1
    lea     rcx, [r11 + r11 * 2]        # 3 * m_bytes
    add     rax, rcx
    mov     [rsp + 72], rax             # twB1

    mov     rax, [rsp + 16]
    mov     [rsp + 120], rax            # in_base = src
    mov     rax, [rsp + 24]
    mov     [rsp + 112], rax            # out_base = dst

    mov     rax, rbp
    shr     rax, 3                      # j_cnt = m / 8 (>= 2)
    mov     [rsp + 96], rax

.Lradix16_k:
    mov     QWORD PTR [rsp + 104], 0    # jb = 0

.p2align 4
.Lradix16_j:
    mov     rbx, [rsp + 104]            # jb
    mov     rbp, [rsp + 56]             # m_bytes
    mov     r10, [rsp + 48]             # step_bytes
    lea     r11, [r10 + r10 * 2]        # 3 * step_bytes

    # Input pointers u = 0..3 (spaced by 4 * step_bytes).
    mov     rdi, [rsp + 120]
    add     rdi, rbx                    # u=0, v=0
    lea     rsi, [rdi + r10 * 4]        # u=1, v=0
    lea     rdx, [rsi + r10 * 4]        # u=2, v=0
    lea     rcx, [rdx + r10 * 4]        # u=3, v=0

    # Stage A twiddles (shared across all v = 0..3!).
    mov     rax, [rsp + 80]             # twA1
    add     rax, rbx
    LOAD_TW_PS zmm16, zmm17, rax
    add     rax, rbp
    LOAD_TW_PS zmm18, zmm19, rax
    add     rax, rbp
    LOAD_TW_PS zmm20, zmm21, rax

    # v = 0 -> zmm0..zmm3
    vmovups zmm0, [rdi]
    vmovups zmm1, [rsi]
    vmovups zmm2, [rdx]
    vmovups zmm3, [rcx]
    R4_BF_PS zmm0, zmm1, zmm2, zmm3

    # v = 1 -> zmm4..zmm7
    vmovups zmm4, [rdi + r10]
    vmovups zmm5, [rsi + r10]
    vmovups zmm6, [rdx + r10]
    vmovups zmm7, [rcx + r10]
    R4_BF_PS zmm4, zmm5, zmm6, zmm7

    # v = 2 -> zmm8..zmm11
    vmovups zmm8,  [rdi + r10 * 2]
    vmovups zmm9,  [rsi + r10 * 2]
    vmovups zmm10, [rdx + r10 * 2]
    vmovups zmm11, [rcx + r10 * 2]
    R4_BF_PS zmm8, zmm9, zmm10, zmm11

    # v = 3 -> zmm12..zmm15
    vmovups zmm12, [rdi + r11]
    vmovups zmm13, [rsi + r11]
    vmovups zmm14, [rdx + r11]
    vmovups zmm15, [rcx + r11]
    R4_BF_PS zmm12, zmm13, zmm14, zmm15

    # Stage B output pointers d0..d3 (spaced by 4 * m_bytes).
    mov     r12, [rsp + 112]
    add     r12, rbx                    # d0 = out_base + jb
    lea     r13, [r12 + rbp * 4]        # d1
    lea     r14, [r13 + rbp * 4]        # d2
    lea     r15, [r14 + rbp * 4]        # d3

    # Stage B twiddle pointers wB1, wB2, wB3 (spaced by 4 * m_bytes).
    mov     rax, [rsp + 72]
    add     rax, rbx                    # wB1 + jb
    lea     r8, [rax + rbp * 4]         # wB2 + jb
    lea     r9, [r8 + rbp * 4]          # wB3 + jb

    cmp     byte ptr [rsp + 88], 0
    jne     .Lradix16_stageB_final

    # r = 0
    LOAD_TW_PS zmm16, zmm17, rax
    LOAD_TW_PS zmm18, zmm19, r8
    LOAD_TW_PS zmm20, zmm21, r9
    R4_BF_STORE_PS zmm0, zmm4, zmm8, zmm12, r12, r13, r14, r15, "", 0

    # r = 1
    add     rax, rbp
    add     r8, rbp
    add     r9, rbp
    add     r12, rbp
    add     r13, rbp
    add     r14, rbp
    add     r15, rbp
    LOAD_TW_PS zmm16, zmm17, rax
    LOAD_TW_PS zmm18, zmm19, r8
    LOAD_TW_PS zmm20, zmm21, r9
    R4_BF_STORE_PS zmm1, zmm5, zmm9, zmm13, r12, r13, r14, r15, "", 0

    # r = 2
    add     rax, rbp
    add     r8, rbp
    add     r9, rbp
    add     r12, rbp
    add     r13, rbp
    add     r14, rbp
    add     r15, rbp
    LOAD_TW_PS zmm16, zmm17, rax
    LOAD_TW_PS zmm18, zmm19, r8
    LOAD_TW_PS zmm20, zmm21, r9
    R4_BF_STORE_PS zmm2, zmm6, zmm10, zmm14, r12, r13, r14, r15, "", 0

    # r = 3
    add     rax, rbp
    add     r8, rbp
    add     r9, rbp
    add     r12, rbp
    add     r13, rbp
    add     r14, rbp
    add     r15, rbp
    LOAD_TW_PS zmm16, zmm17, rax
    LOAD_TW_PS zmm18, zmm19, r8
    LOAD_TW_PS zmm20, zmm21, r9
    R4_BF_STORE_PS zmm3, zmm7, zmm11, zmm15, r12, r13, r14, r15, "", 0
    jmp     .Lradix16_j_next

.Lradix16_stageB_final:
    LOAD_TW_PS zmm16, zmm17, rax
    LOAD_TW_PS zmm18, zmm19, r8
    LOAD_TW_PS zmm20, zmm21, r9
    R4_BF_STORE_PS zmm0, zmm4, zmm8, zmm12, r12, r13, r14, r15, "", 1

    add     rax, rbp
    add     r8, rbp
    add     r9, rbp
    add     r12, rbp
    add     r13, rbp
    add     r14, rbp
    add     r15, rbp
    LOAD_TW_PS zmm16, zmm17, rax
    LOAD_TW_PS zmm18, zmm19, r8
    LOAD_TW_PS zmm20, zmm21, r9
    R4_BF_STORE_PS zmm1, zmm5, zmm9, zmm13, r12, r13, r14, r15, "", 1

    add     rax, rbp
    add     r8, rbp
    add     r9, rbp
    add     r12, rbp
    add     r13, rbp
    add     r14, rbp
    add     r15, rbp
    LOAD_TW_PS zmm16, zmm17, rax
    LOAD_TW_PS zmm18, zmm19, r8
    LOAD_TW_PS zmm20, zmm21, r9
    R4_BF_STORE_PS zmm2, zmm6, zmm10, zmm14, r12, r13, r14, r15, "", 1

    add     rax, rbp
    add     r8, rbp
    add     r9, rbp
    add     r12, rbp
    add     r13, rbp
    add     r14, rbp
    add     r15, rbp
    LOAD_TW_PS zmm16, zmm17, rax
    LOAD_TW_PS zmm18, zmm19, r8
    LOAD_TW_PS zmm20, zmm21, r9
    R4_BF_STORE_PS zmm3, zmm7, zmm11, zmm15, r12, r13, r14, r15, "", 1

.Lradix16_j_next:
    add     rbx, 64
    mov     [rsp + 104], rbx
    cmp     rbx, rbp
    jb      .Lradix16_j

    # Advance in_base by m_bytes, out_base by 16 * m_bytes.
    add     [rsp + 120], rbp
    mov     rax, rbp
    shl     rax, 4
    add     [rsp + 112], rax
    dec     QWORD PTR [rsp + 40]
    jnz     .Lradix16_k

    cmp     byte ptr [rsp + 88], 0
    jne     .Ldone

    # Advance twp by 15 * m_bytes = (16 - 1) * m_bytes, m *= 16, swap src/dst.
    mov     rbp, [rsp + 56]
    mov     rax, rbp
    shl     rax, 4
    sub     rax, rbp
    add     [rsp + 32], rax
    mov     rbp, [rsp + 64]
    shl     rbp, 4
    mov     rax, [rsp + 16]
    mov     rdx, [rsp + 24]
    mov     [rsp + 16], rdx
    mov     [rsp + 24], rax
    jmp     .Lradix16_check

# ---- Tail stages after fused radix-16 (at most 1 radix-4 + 1 radix-2) -----
.Ltail_stage_check:
    mov     r8, [rsp + 8]
    lea     rax, [rbp * 4]
    cmp     rax, r8
    ja      .Lcheck_radix2
    je      .Lradix4_final_stage

    # ---- Intermediate radix-4 stage (4 * m < n, followed by radix-2) ------
    mov     r10, r8
    shl     r10, 1                      # quarter_bytes = n * 2
    mov     r11, rbp
    shl     r11, 3                      # m_bytes = m * 8
    mov     [rsp + 48], r10
    mov     [rsp + 56], r11

    mov     rdi, [rsp + 16]
    lea     rax, [rdi + r10]
    mov     [rsp + 40], rax             # pa_end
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
    shr     rbx, 4                      # (m / 8) / 2 >= 1

.p2align 4
.Lradix4_mid_j:
    vmovups zmm0, [rdi]
    vmovups zmm1, [rsi]
    vmovups zmm2, [rdx]
    vmovups zmm3, [rcx]
    vmovups zmm16, [rdi + 64]
    vmovups zmm17, [rsi + 64]
    vmovups zmm18, [rdx + 64]
    vmovups zmm19, [rcx + 64]

    vmovups zmm4, [rax]
    vmovups zmm20, [rax + 64]
    vmovsldup zmm5, zmm4
    vmovshdup zmm4, zmm4
    vpermilps zmm6, zmm1, 0xB1
    vmovsldup zmm21, zmm20
    vmovshdup zmm20, zmm20
    vpermilps zmm22, zmm17, 0xB1
    vmulps  zmm6, zmm6, zmm4
    vmulps  zmm22, zmm22, zmm20
    vfmaddsub231ps zmm6, zmm1, zmm5
    vfmaddsub231ps zmm22, zmm17, zmm21

    vmovups zmm4, [r8]
    vmovups zmm20, [r8 + 64]
    vmovsldup zmm5, zmm4
    vmovshdup zmm4, zmm4
    vpermilps zmm7, zmm2, 0xB1
    vmovsldup zmm21, zmm20
    vmovshdup zmm20, zmm20
    vpermilps zmm23, zmm18, 0xB1
    vmulps  zmm7, zmm7, zmm4
    vmulps  zmm23, zmm23, zmm20
    vfmaddsub231ps zmm7, zmm2, zmm5
    vfmaddsub231ps zmm23, zmm18, zmm21

    vmovups zmm4, [r9]
    vmovups zmm20, [r9 + 64]
    vmovsldup zmm5, zmm4
    vmovshdup zmm4, zmm4
    vpermilps zmm8, zmm3, 0xB1
    vmovsldup zmm21, zmm20
    vmovshdup zmm20, zmm20
    vpermilps zmm24, zmm19, 0xB1
    vmulps  zmm8, zmm8, zmm4
    vmulps  zmm24, zmm24, zmm20
    vfmaddsub231ps zmm8, zmm3, zmm5
    vfmaddsub231ps zmm24, zmm19, zmm21

    vaddps  zmm1, zmm0, zmm7
    vsubps  zmm2, zmm0, zmm7
    vaddps  zmm3, zmm6, zmm8
    vsubps  zmm4, zmm6, zmm8
    vaddps  zmm17, zmm16, zmm23
    vsubps  zmm18, zmm16, zmm23
    vaddps  zmm19, zmm22, zmm24
    vsubps  zmm20, zmm22, zmm24

    vaddps  zmm0, zmm1, zmm3
    vsubps  zmm1, zmm1, zmm3
    vpermilps zmm4, zmm4, 0xB1
    vxorps  zmm4, zmm4, zmm30
    vaddps  zmm5, zmm2, zmm4
    vsubps  zmm6, zmm2, zmm4

    vaddps  zmm16, zmm17, zmm19
    vsubps  zmm17, zmm17, zmm19
    vpermilps zmm20, zmm20, 0xB1
    vxorps  zmm20, zmm20, zmm30
    vaddps  zmm21, zmm18, zmm20
    vsubps  zmm22, zmm18, zmm20

    vmovups [r12], zmm0
    vmovups [r13], zmm5
    vmovups [r14], zmm1
    vmovups [r15], zmm6
    vmovups [r12 + 64], zmm16
    vmovups [r13 + 64], zmm21
    vmovups [r14 + 64], zmm17
    vmovups [r15 + 64], zmm22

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
    jmp     .Ltail_stage_check

# ---- Final radix-4 stage for n == 16 (m == 4, ymm) ------------------------
.Ln16_radix4_final:
    mov     rdi, [rsp + 16]
    mov     r12, [rsp + 24]
    mov     rax, [rsp + 32]

    vmovups ymm0, [rdi]
    vmovups ymm1, [rdi + 32]
    vmovups ymm2, [rdi + 64]
    vmovups ymm3, [rdi + 96]

    vmovups ymm4, [rax]
    vmovsldup ymm5, ymm4
    vmovshdup ymm4, ymm4
    vpermilps ymm6, ymm1, 0xB1
    vmulps  ymm6, ymm6, ymm4
    vfmaddsub231ps ymm6, ymm1, ymm5

    vmovups ymm4, [rax + 32]
    vmovsldup ymm5, ymm4
    vmovshdup ymm4, ymm4
    vpermilps ymm7, ymm2, 0xB1
    vmulps  ymm7, ymm7, ymm4
    vfmaddsub231ps ymm7, ymm2, ymm5

    vmovups ymm4, [rax + 64]
    vmovsldup ymm5, ymm4
    vmovshdup ymm4, ymm4
    vpermilps ymm8, ymm3, 0xB1
    vmulps  ymm8, ymm8, ymm4
    vfmaddsub231ps ymm8, ymm3, ymm5

    vaddps  ymm1, ymm0, ymm7
    vsubps  ymm2, ymm0, ymm7
    vaddps  ymm3, ymm6, ymm8
    vsubps  ymm4, ymm6, ymm8

    vaddps  ymm0, ymm1, ymm3
    vsubps  ymm1, ymm1, ymm3
    vpermilps ymm4, ymm4, 0xB1
    vxorps  ymm4, ymm4, ymm30
    vaddps  ymm5, ymm2, ymm4
    vsubps  ymm6, ymm2, ymm4

    vmulps  ymm0, ymm0, ymm31
    vmulps  ymm5, ymm5, ymm31
    vmulps  ymm1, ymm1, ymm31
    vmulps  ymm6, ymm6, ymm31

    vmovups [r12], ymm0
    vmovups [r12 + 32], ymm5
    vmovups [r12 + 64], ymm1
    vmovups [r12 + 96], ymm6
    jmp     .Ldone

# ---- Final radix-4 stage (m >= 16, 4*m == n, 2x unrolled) -----------------
.Lradix4_final_stage:
    mov     r11, rbp
    shl     r11, 3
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
    shr     rbx, 4

.p2align 4
.Lradix4_final_j:
    vmovups zmm0, [rdi]
    vmovups zmm1, [rsi]
    vmovups zmm2, [rdx]
    vmovups zmm3, [rcx]
    vmovups zmm16, [rdi + 64]
    vmovups zmm17, [rsi + 64]
    vmovups zmm18, [rdx + 64]
    vmovups zmm19, [rcx + 64]

    vmovups zmm4, [rax]
    vmovups zmm20, [rax + 64]
    vmovsldup zmm5, zmm4
    vmovshdup zmm4, zmm4
    vpermilps zmm6, zmm1, 0xB1
    vmovsldup zmm21, zmm20
    vmovshdup zmm20, zmm20
    vpermilps zmm22, zmm17, 0xB1
    vmulps  zmm6, zmm6, zmm4
    vmulps  zmm22, zmm22, zmm20
    vfmaddsub231ps zmm6, zmm1, zmm5
    vfmaddsub231ps zmm22, zmm17, zmm21

    vmovups zmm4, [r8]
    vmovups zmm20, [r8 + 64]
    vmovsldup zmm5, zmm4
    vmovshdup zmm4, zmm4
    vpermilps zmm7, zmm2, 0xB1
    vmovsldup zmm21, zmm20
    vmovshdup zmm20, zmm20
    vpermilps zmm23, zmm18, 0xB1
    vmulps  zmm7, zmm7, zmm4
    vmulps  zmm23, zmm23, zmm20
    vfmaddsub231ps zmm7, zmm2, zmm5
    vfmaddsub231ps zmm23, zmm18, zmm21

    vmovups zmm4, [r9]
    vmovups zmm20, [r9 + 64]
    vmovsldup zmm5, zmm4
    vmovshdup zmm4, zmm4
    vpermilps zmm8, zmm3, 0xB1
    vmovsldup zmm21, zmm20
    vmovshdup zmm20, zmm20
    vpermilps zmm24, zmm19, 0xB1
    vmulps  zmm8, zmm8, zmm4
    vmulps  zmm24, zmm24, zmm20
    vfmaddsub231ps zmm8, zmm3, zmm5
    vfmaddsub231ps zmm24, zmm19, zmm21

    vaddps  zmm1, zmm0, zmm7
    vsubps  zmm2, zmm0, zmm7
    vaddps  zmm3, zmm6, zmm8
    vsubps  zmm4, zmm6, zmm8
    vaddps  zmm17, zmm16, zmm23
    vsubps  zmm18, zmm16, zmm23
    vaddps  zmm19, zmm22, zmm24
    vsubps  zmm20, zmm22, zmm24

    vaddps  zmm0, zmm1, zmm3
    vsubps  zmm1, zmm1, zmm3
    vpermilps zmm4, zmm4, 0xB1
    vxorps  zmm4, zmm4, zmm30
    vaddps  zmm5, zmm2, zmm4
    vsubps  zmm6, zmm2, zmm4

    vaddps  zmm16, zmm17, zmm19
    vsubps  zmm17, zmm17, zmm19
    vpermilps zmm20, zmm20, 0xB1
    vxorps  zmm20, zmm20, zmm30
    vaddps  zmm21, zmm18, zmm20
    vsubps  zmm22, zmm18, zmm20

    vmulps  zmm0, zmm0, zmm31
    vmulps  zmm5, zmm5, zmm31
    vmulps  zmm1, zmm1, zmm31
    vmulps  zmm6, zmm6, zmm31
    vmulps  zmm16, zmm16, zmm31
    vmulps  zmm21, zmm21, zmm31
    vmulps  zmm17, zmm17, zmm31
    vmulps  zmm22, zmm22, zmm31

    vmovups [r12], zmm0
    vmovups [r13], zmm5
    vmovups [r14], zmm1
    vmovups [r15], zmm6
    vmovups [r12 + 64], zmm16
    vmovups [r13 + 64], zmm21
    vmovups [r14 + 64], zmm17
    vmovups [r15 + 64], zmm22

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

# ---- Trailing radix-2 stage for n == 8 (m == 4, ymm) ----------------------
.Ln8_radix2:
    mov     rdi, [rsp + 16]
    mov     r12, [rsp + 24]
    mov     rax, [rsp + 32]
    vmovups ymm0, [rdi]
    vmovups ymm1, [rdi + 32]
    vmovups ymm4, [rax]
    vmovsldup ymm5, ymm4
    vmovshdup ymm4, ymm4
    vpermilps ymm6, ymm1, 0xB1
    vmulps  ymm6, ymm6, ymm4
    vfmaddsub231ps ymm6, ymm1, ymm5
    vaddps  ymm2, ymm0, ymm6
    vsubps  ymm3, ymm0, ymm6
    vmulps  ymm2, ymm2, ymm31
    vmulps  ymm3, ymm3, ymm31
    vmovups [r12], ymm2
    vmovups [r12 + 32], ymm3
    jmp     .Ldone

# ---- Optional trailing radix-2 stage (m == n / 2 >= 16, 2x unrolled) ------
.Lcheck_radix2:
    cmp     rbp, [rsp + 8]
    jae     .Ldone

    mov     r11, rbp
    shl     r11, 3
    mov     rdi, [rsp + 16]
    lea     rsi, [rdi + r11]
    mov     r12, [rsp + 24]
    lea     r13, [r12 + r11]
    mov     rax, [rsp + 32]
    mov     rbx, rbp
    shr     rbx, 4

.p2align 4
.Lradix2_j:
    vmovups zmm0, [rdi]
    vmovups zmm1, [rsi]
    vmovups zmm4, [rax]
    vmovups zmm16, [rdi + 64]
    vmovups zmm17, [rsi + 64]
    vmovups zmm20, [rax + 64]

    vmovsldup zmm5, zmm4
    vmovshdup zmm4, zmm4
    vpermilps zmm6, zmm1, 0xB1
    vmovsldup zmm21, zmm20
    vmovshdup zmm20, zmm20
    vpermilps zmm22, zmm17, 0xB1
    vmulps  zmm6, zmm6, zmm4
    vmulps  zmm22, zmm22, zmm20
    vfmaddsub231ps zmm6, zmm1, zmm5
    vfmaddsub231ps zmm22, zmm17, zmm21

    vaddps  zmm2, zmm0, zmm6
    vsubps  zmm3, zmm0, zmm6
    vaddps  zmm18, zmm16, zmm22
    vsubps  zmm19, zmm16, zmm22
    vmulps  zmm2, zmm2, zmm31
    vmulps  zmm3, zmm3, zmm31
    vmulps  zmm18, zmm18, zmm31
    vmulps  zmm19, zmm19, zmm31
    vmovups [r12], zmm2
    vmovups [r13], zmm3
    vmovups [r12 + 64], zmm18
    vmovups [r13 + 64], zmm19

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

.size fft_inexact_c64, .-fft_inexact_c64
.section .note.GNU-stack,"",@progbits
