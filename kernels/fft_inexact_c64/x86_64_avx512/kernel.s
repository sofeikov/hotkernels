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
#   Out-of-place auto-sorting Stockham radix-4 FFT with trailing radix-2 stage
#   when log2(n) is odd. Processes eight interleaved complex64 elements per
#   512-bit ZMM register (`[r0, i0, ..., r7, i7]`), using `vmovsldup`/`vmovshdup`
#   + `vpermilps(..., 0xB1)` + `vmulps` + `vfmaddsub231ps` for complex multiply
#   and `vpermilps(..., 0xB1)` + `vxorps` for `-i` rotation.
#   - Stage 0 checks IEEE-754 float32 exponent bits via integer AVX-512F
#     (`vpandd` + `vpmaxud`) without touching FP flags; any component with
#     biased exponent >= 0xE0 (|v| >= 2^97, inf, or any NaN) returns
#     HK_KERNEL_DECLINED (-1).
#   - Specializes m = 4 (n >= 32) by broadcasting w1..w3 into zmm16..zmm21 via
#     `vbroadcastf64x4` and pairing two k blocks per zmm register via
#     `vinsertf64x4` / `vextractf64x4`.
#   - General radix-4 intermediate/final and trailing radix-2 stages (m >= 16)
#     are 2x unrolled using zmm0..zmm8 and zmm16..zmm24 with zero spills.
#
# Runs vzeroupper before every ret that executes after touching any ymm/zmm.
# Uses only x86-64-v4 instructions. No external calls, no writable data.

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
    vmovups xmm1, [rdi]                 # 2 complex64 = 16 bytes
    vpandd  xmm2, xmm1, [rip + .Lconst_abs_f32]
    vpshufd xmm3, xmm2, 0x4E
    vpmaxud xmm2, xmm2, xmm3
    vpshufd xmm3, xmm2, 0xB1
    vpmaxud xmm2, xmm2, xmm3
    vmovd   eax, xmm2
    cmp     eax, 0x70000000
    jae     .Ldecline_nosave
    vbroadcastss xmm0, xmm0
    vmovhlps xmm2, xmm1, xmm1           # [b_r, b_i, ...]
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
    vmovups ymm1, [rdi]                 # [a, b, c, d] = 32 bytes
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
    vxorps  ymm7, ymm7, ymm6            # [scale, -scale, ...]
.Ln4_fwd:
    vextractf128 xmm2, ymm1, 1          # [c, d]
    vaddps  xmm3, xmm1, xmm2            # [t0, t2]
    vsubps  xmm4, xmm1, xmm2            # [t1, t3]
    vmovhlps xmm5, xmm3, xmm3           # t2
    vmovhlps xmm8, xmm4, xmm4           # t3
    vaddps  xmm9, xmm3, xmm5            # y0
    vsubps  xmm10, xmm3, xmm5           # y2
    vpermilps xmm8, xmm8, 0xB1          # [t3_i, t3_r, ...]
    vxorps  xmm8, xmm8, xmm6            # -i * t3
    vaddps  xmm11, xmm4, xmm8           # y1
    vsubps  xmm12, xmm4, xmm8           # y3
    vmovlhps xmm9, xmm9, xmm11          # [y0, y1]
    vmovlhps xmm10, xmm10, xmm12        # [y2, y3]
    vinsertf128 ymm9, ymm9, xmm10, 1    # [y0, y1, y2, y3]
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
    sub     rsp, 72

    mov     [rsp + 8], r8               # n
    mov     [rsp + 32], rsi             # twp
    xor     eax, eax
    test    r9, r9
    setg    al
    mov     [rsp + 0], rax              # inv

    vmovaps zmm15, [rip + .Lconst_conj_f32]
    vbroadcastss zmm14, xmm0
    test    rax, rax
    jz      .Lscale_ready
    vxorps  zmm14, zmm14, zmm15
.Lscale_ready:

    tzcnt   r10, r8
    inc     r10
    shr     r10, 1
    test    r10, 1
    mov     r11, rcx
    mov     r12, rdx
    cmovnz  r11, rdx                    # dst
    cmovnz  r12, rcx                    # other
    mov     [rsp + 24], r11
    mov     [rsp + 16], r12

    vmovdqa32 zmm12, [rip + .Lconst_abs_f32]
    vpxord  zmm13, zmm13, zmm13
    vpxord  zmm11, zmm11, zmm11
    test    rax, rax
    jz      .Lstage0_conj_ready
    vmovaps zmm11, zmm15
.Lstage0_conj_ready:

    cmp     r8, 8
    je      .Ln8_stage0
    cmp     r8, 16
    je      .Ln16_stage0

    # ---- Stage 0 for n >= 32 (q0 >= 8, 8 butterflies per zmm iter) --------
    mov     r10, r8
    shr     r10, 2                      # q0 = n / 4
    mov     r12, r10
    shl     r12, 3                      # q0_bytes = q0 * 8
    mov     r13, rdi
    lea     r14, [r13 + r12]
    lea     r15, [r14 + r12]
    lea     rbx, [r15 + r12]
    mov     rbp, r11
    shr     r10, 3                      # q0 / 8 >= 1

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

    vaddps  zmm4, zmm0, zmm2            # t0
    vsubps  zmm5, zmm0, zmm2            # t1
    vaddps  zmm6, zmm1, zmm3            # t2
    vsubps  zmm7, zmm1, zmm3            # t3

    vaddps  zmm0, zmm4, zmm6            # y0
    vsubps  zmm2, zmm4, zmm6            # y2
    vpermilps zmm7, zmm7, 0xB1
    vxorps  zmm7, zmm7, zmm15           # -i * t3
    vaddps  zmm1, zmm5, zmm7            # y1
    vsubps  zmm3, zmm5, zmm7            # y3

    # 8x4 transpose of 64-bit complex64 elements (y0..y3) -> 4 zmm stores (256B).
    vunpcklpd zmm4, zmm0, zmm1          # [(y0,y1) for idx 0, 2, 4, 6]
    vunpckhpd zmm5, zmm0, zmm1          # [(y0,y1) for idx 1, 3, 5, 7]
    vunpcklpd zmm6, zmm2, zmm3          # [(y2,y3) for idx 0, 2, 4, 6]
    vunpckhpd zmm7, zmm2, zmm3          # [(y2,y3) for idx 1, 3, 5, 7]

    vshuff64x2 zmm8,  zmm4, zmm6, 0x88  # [p0_01, p4_01, p0_23, p4_23]
    vshuff64x2 zmm9,  zmm4, zmm6, 0xDD  # [p2_01, p6_01, p2_23, p6_23]
    vshuff64x2 zmm10, zmm5, zmm7, 0x88  # [p1_01, p5_01, p1_23, p5_23]
    vshuff64x2 zmm16, zmm5, zmm7, 0xDD  # [p3_01, p7_01, p3_23, p7_23]

    vshuff64x2 zmm0, zmm8, zmm10, 0x88  # [b0, b1]
    vshuff64x2 zmm1, zmm9, zmm16, 0x88  # [b2, b3]
    vshuff64x2 zmm2, zmm8, zmm10, 0xDD  # [b4, b5]
    vshuff64x2 zmm3, zmm9, zmm16, 0xDD  # [b6, b7]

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

# ---- Stage 0 for n == 16 (q0 == 4, 4 butterflies using ymm) ---------------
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
    vpmaxud ymm13, ymm13, ymm4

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
    vxorps  ymm7, ymm7, ymm15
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

# ---- Stage 0 for n == 8 (q0 == 2, 2 butterflies using xmm) ----------------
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
    vpmaxud ymm13, ymm13, ymm4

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
    vxorps  xmm7, xmm7, xmm15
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

    # ---- Specialized m = 4 intermediate stage (n >= 32, q = n/16 >= 2 even) -
    # Broadcast w1..w3 (32B each) into both 256-bit halves of zmm16..zmm21.
    mov     rax, [rsp + 32]
    vbroadcastf64x4 zmm4, YMMWORD PTR [rax]
    vmovsldup zmm16, zmm4               # w1_r
    vmovshdup zmm17, zmm4               # w1_i
    vbroadcastf64x4 zmm4, YMMWORD PTR [rax + 32]
    vmovsldup zmm18, zmm4               # w2_r
    vmovshdup zmm19, zmm4               # w2_i
    vbroadcastf64x4 zmm4, YMMWORD PTR [rax + 64]
    vmovsldup zmm20, zmm4               # w3_r
    vmovshdup zmm21, zmm4               # w3_i

    mov     r10, r8
    shl     r10, 1                      # quarter_bytes = (n / 4) * 8 = n * 2
    mov     rdi, [rsp + 16]
    lea     rsi, [rdi + r10]
    lea     rdx, [rsi + r10]
    lea     rcx, [rdx + r10]
    mov     r12, [rsp + 24]
    mov     rbx, r8
    shr     rbx, 5                      # (n / 16) / 2 >= 1 (two k blocks per zmm)

.p2align 4
.Lm4_mid_k2:
    # Pack block k (low ymm) and block k+1 (high ymm) into zmm0..zmm3.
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

    vaddps  zmm1, zmm0, zmm7            # t0
    vsubps  zmm2, zmm0, zmm7            # t1
    vaddps  zmm3, zmm6, zmm8            # t2
    vsubps  zmm4, zmm6, zmm8            # t3

    vaddps  zmm0, zmm1, zmm3            # y0
    vsubps  zmm1, zmm1, zmm3            # y2
    vpermilps zmm4, zmm4, 0xB1
    vxorps  zmm4, zmm4, zmm15
    vaddps  zmm5, zmm2, zmm4            # y1
    vsubps  zmm6, zmm2, zmm4            # y3

    # Store block k to [r12..r12+96] and block k+1 to [r12+128..r12+224].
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

# ---- Remaining radix-4 stages: m = 16, 64, ..., while 4*m <= n ------------
.Lradix4_stage_check:
    mov     r8, [rsp + 8]
    lea     rax, [rbp * 4]
    cmp     rax, r8
    ja      .Lcheck_radix2
    je      .Lradix4_final_stage

    # ---- Intermediate radix-4 stage (m >= 16, m/8 >= 2 even) --------------
    mov     r10, r8
    shl     r10, 1                      # quarter_bytes = (n / 4) * 8 = n * 2
    mov     r11, rbp
    shl     r11, 3                      # m_bytes = m * 8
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
    shr     rbx, 4                      # (m / 8) / 2 >= 1 (2x unrolled)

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
    vxorps  zmm4, zmm4, zmm15
    vaddps  zmm5, zmm2, zmm4
    vsubps  zmm6, zmm2, zmm4

    vaddps  zmm16, zmm17, zmm19
    vsubps  zmm17, zmm17, zmm19
    vpermilps zmm20, zmm20, 0xB1
    vxorps  zmm20, zmm20, zmm15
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
    jmp     .Lradix4_stage_check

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
    vxorps  ymm4, ymm4, ymm15
    vaddps  ymm5, ymm2, ymm4
    vsubps  ymm6, ymm2, ymm4

    vmulps  ymm0, ymm0, ymm14
    vmulps  ymm5, ymm5, ymm14
    vmulps  ymm1, ymm1, ymm14
    vmulps  ymm6, ymm6, ymm14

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
    shr     rbx, 4                      # (m / 8) / 2 >= 1 (2x unrolled)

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
    vxorps  zmm4, zmm4, zmm15
    vaddps  zmm5, zmm2, zmm4
    vsubps  zmm6, zmm2, zmm4

    vaddps  zmm16, zmm17, zmm19
    vsubps  zmm17, zmm17, zmm19
    vpermilps zmm20, zmm20, 0xB1
    vxorps  zmm20, zmm20, zmm15
    vaddps  zmm21, zmm18, zmm20
    vsubps  zmm22, zmm18, zmm20

    vmulps  zmm0, zmm0, zmm14
    vmulps  zmm5, zmm5, zmm14
    vmulps  zmm1, zmm1, zmm14
    vmulps  zmm6, zmm6, zmm14
    vmulps  zmm16, zmm16, zmm14
    vmulps  zmm21, zmm21, zmm14
    vmulps  zmm17, zmm17, zmm14
    vmulps  zmm22, zmm22, zmm14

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
    vmulps  ymm2, ymm2, ymm14
    vmulps  ymm3, ymm3, ymm14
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
    shr     rbx, 4                      # (m / 8) / 2 >= 1 (2x unrolled)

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
    vmulps  zmm2, zmm2, zmm14
    vmulps  zmm3, zmm3, zmm14
    vmulps  zmm18, zmm18, zmm14
    vmulps  zmm19, zmm19, zmm14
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
    add     rsp, 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

.size fft_inexact_c64, .-fft_inexact_c64
.section .note.GNU-stack,"",@progbits
