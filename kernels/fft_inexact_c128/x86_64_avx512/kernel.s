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
#   Out-of-place auto-sorting Stockham radix-4 FFT with trailing radix-2 stage
#   when log2(n) is odd. Processes four interleaved complex128 elements per
#   512-bit ZMM register (`[re0, im0, re1, im1, re2, im2, re3, im3]`), using
#   `vmovddup`/`vpermilpd` + `vmulpd` + `vfmaddsub231pd` for complex multiply
#   and `vpermilpd(..., 0x55)` + `vxorpd` for `-i` rotation.
#   - Stage 0 (n >= 16) checks IEEE-754 exponent bits via integer AVX-512F
#     (`vpandd` + `vpmaxud`) without touching FP flags; any component with
#     biased exponent >= 0x700 (|v| >= 2^769, inf, or any NaN) returns
#     HK_KERNEL_DECLINED (-1).
#   - Specializes m = 4 (n >= 32) with w1..w3 real/imag hoisted into zmm16..zmm21
#     and 2x unrolling across k blocks (zero inner loop branch, zero twiddle
#     reloads).
#   - General radix-4 intermediate and final stages (m >= 16) are 2x unrolled
#     using zmm0..zmm8 and zmm16..zmm24 with zero register spills.
#
# Runs vzeroupper before every ret that executes after touching any ymm/zmm.
# Uses only x86-64-v4 instructions. No external calls, no writable data.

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
    vmovupd ymm1, [rdi]                 # [a, b]
    vmovupd ymm2, [rdi + 32]            # [c, d]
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
    vbroadcastsd ymm7, xmm0             # [scale, scale, scale, scale]
    test    r9, r9
    jle     .Ln4_fwd
    vxorpd  ymm1, ymm1, ymm6
    vxorpd  ymm2, ymm2, ymm6
    vxorpd  ymm7, ymm7, ymm6            # [scale, -scale, scale, -scale]
.Ln4_fwd:
    vaddpd  ymm3, ymm1, ymm2            # low=t0, high=t2
    vsubpd  ymm4, ymm1, ymm2            # low=t1, high=t3
    vextractf128 xmm5, ymm3, 1          # t2
    vextractf128 xmm8, ymm4, 1          # t3
    vaddpd  xmm9, xmm3, xmm5            # y0
    vsubpd  xmm10, xmm3, xmm5           # y2
    vpermilpd xmm8, xmm8, 0x5           # [t3_i, t3_r]
    vxorpd  xmm8, xmm8, xmm6            # -i*t3
    vaddpd  xmm11, xmm4, xmm8           # y1
    vsubpd  xmm12, xmm4, xmm8           # y3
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
    sub     rsp, 72

    # Stack locals (16-byte aligned rsp):
    #   [rsp + 0]  = inv (0 or 1)
    #   [rsp + 8]  = n
    #   [rsp + 16] = src
    #   [rsp + 24] = dst
    #   [rsp + 32] = twp
    #   [rsp + 40] = pa_end
    #   [rsp + 48] = quarter_bytes
    #   [rsp + 56] = m_bytes
    mov     [rsp + 8], r8               # n
    mov     [rsp + 32], rsi             # twp
    xor     eax, eax
    test    r9, r9
    setg    al
    mov     [rsp + 0], rax              # inv

    # zmm15 = [0.0, -0.0, ...] (conjugation / -i rotation mask)
    # zmm14 = [scale, inv ? -scale : scale, ...]
    vmovapd zmm15, [rip + .Lconst_conj]
    vbroadcastsd zmm14, xmm0
    test    rax, rax
    jz      .Lscale_ready
    vxorpd  zmm14, zmm14, zmm15
.Lscale_ready:

    # p = tzcnt(n), stages = (p + 1) >> 1
    tzcnt   r10, r8
    inc     r10
    shr     r10, 1
    # If stages is odd, Stage 0 writes to out (rdx), else scratch (rcx).
    test    r10, 1
    mov     r11, rcx                    # dst if even
    mov     r12, rdx                    # other if even
    cmovnz  r11, rdx                    # dst if odd
    cmovnz  r12, rcx                    # other if odd
    mov     [rsp + 24], r11             # dst
    mov     [rsp + 16], r12             # other (becomes src after swap)

    # zmm12 = .Lconst_abs_hi, zmm13 = running max_hi, zmm11 = input conj mask
    vmovdqa32 zmm12, [rip + .Lconst_abs_hi]
    vpxord  zmm13, zmm13, zmm13
    vpxord  zmm11, zmm11, zmm11
    test    rax, rax
    jz      .Lstage0_mask_ready
    vmovapd zmm11, zmm15
.Lstage0_mask_ready:

    cmp     r8, 8
    je      .Ln8_stage0

    # ---- Stage 0 for n >= 16: radix-4, m = 1, q0 = n / 4 (>= 4, mult of 4) -
    mov     r10, r8
    shr     r10, 2                      # q0 = n / 4
    mov     r12, r10
    shl     r12, 4                      # q0_bytes = q0 * 16
    mov     r13, rdi                    # pa = x
    lea     r14, [r13 + r12]            # pb = x + q0
    lea     r15, [r14 + r12]            # pc = x + 2*q0
    lea     rbx, [r15 + r12]            # pd = x + 3*q0
    mov     rbp, r11                    # dst_ptr = dst
    shr     r10, 2                      # loop_cnt = q0 / 4 (>= 1)

.p2align 4
.Lstage0_loop:
    vmovupd zmm0, [r13]
    vmovupd zmm1, [r14]
    vmovupd zmm2, [r15]
    vmovupd zmm3, [rbx]

    # Exponent check without touching FP flags.
    vpandd  zmm4, zmm0, zmm12
    vpandd  zmm5, zmm1, zmm12
    vpandd  zmm6, zmm2, zmm12
    vpandd  zmm7, zmm3, zmm12
    vpmaxud zmm4, zmm4, zmm5
    vpmaxud zmm6, zmm6, zmm7
    vpmaxud zmm4, zmm4, zmm6
    vpmaxud zmm13, zmm13, zmm4

    # Branchless input conjugation for inverse FFT.
    vxorpd  zmm0, zmm0, zmm11
    vxorpd  zmm1, zmm1, zmm11
    vxorpd  zmm2, zmm2, zmm11
    vxorpd  zmm3, zmm3, zmm11

    # Radix-4 butterfly (4 independent butterflies across 128-bit lanes):
    vaddpd  zmm4, zmm0, zmm2            # t0 = a + c
    vsubpd  zmm5, zmm0, zmm2            # t1 = a - c
    vaddpd  zmm6, zmm1, zmm3            # t2 = b + d
    vsubpd  zmm7, zmm1, zmm3            # t3 = b - d

    vaddpd  zmm0, zmm4, zmm6            # y0 = t0 + t2
    vsubpd  zmm2, zmm4, zmm6            # y2 = t0 - t2
    vpermilpd zmm7, zmm7, 0x55          # [t3_i, t3_r, ...]
    vxorpd  zmm7, zmm7, zmm15           # -i * t3
    vaddpd  zmm1, zmm5, zmm7            # y1 = t1 - i*t3
    vsubpd  zmm3, zmm5, zmm7            # y3 = t1 + i*t3

    # 4x4 transpose of 128-bit complex128 lanes -> 4 contiguous zmm stores (256B).
    vshuff64x2 zmm4, zmm0, zmm1, 0x88   # [y0[0], y0[2], y1[0], y1[2]]
    vshuff64x2 zmm5, zmm0, zmm1, 0xDD   # [y0[1], y0[3], y1[1], y1[3]]
    vshuff64x2 zmm6, zmm2, zmm3, 0x88   # [y2[0], y2[2], y3[0], y3[2]]
    vshuff64x2 zmm7, zmm2, zmm3, 0xDD   # [y2[1], y2[3], y3[1], y3[3]]
    vshuff64x2 zmm0, zmm4, zmm6, 0x88   # [y0[0], y1[0], y2[0], y3[0]]
    vshuff64x2 zmm1, zmm5, zmm7, 0x88   # [y0[1], y1[1], y2[1], y3[1]]
    vshuff64x2 zmm2, zmm4, zmm6, 0xDD   # [y0[2], y1[2], y2[2], y3[2]]
    vshuff64x2 zmm3, zmm5, zmm7, 0xDD   # [y0[3], y1[3], y2[3], y3[3]]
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

# ---- Stage 0 for n == 8 (q0 == 2, 2 butterflies using ymm) ----------------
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
    vpmaxud ymm13, ymm13, ymm4

    vxorpd  ymm0, ymm0, ymm11
    vxorpd  ymm1, ymm1, ymm11
    vxorpd  ymm2, ymm2, ymm11
    vxorpd  ymm3, ymm3, ymm11

    vaddpd  ymm4, ymm0, ymm2
    vsubpd  ymm5, ymm0, ymm2
    vaddpd  ymm6, ymm1, ymm3
    vsubpd  ymm7, ymm1, ymm3

    vaddpd  ymm0, ymm4, ymm6            # y0
    vsubpd  ymm2, ymm4, ymm6            # y2
    vpermilpd ymm7, ymm7, 0x5
    vxorpd  ymm7, ymm7, ymm15
    vaddpd  ymm1, ymm5, ymm7            # y1
    vsubpd  ymm3, ymm5, ymm7            # y3

    vperm2f128 ymm4, ymm0, ymm1, 0x20   # [y0[0], y1[0]]
    vperm2f128 ymm5, ymm2, ymm3, 0x20   # [y2[0], y3[0]]
    vperm2f128 ymm6, ymm0, ymm1, 0x31   # [y0[1], y1[1]]
    vperm2f128 ymm7, ymm2, ymm3, 0x31   # [y2[1], y3[1]]
    vmovupd [r11], ymm4
    vmovupd [r11 + 32], ymm5
    vmovupd [r11 + 64], ymm6
    vmovupd [r11 + 96], ymm7

.Lstage0_exp_check:
    # Collapse zmm13 max exponent across all 16 dwords.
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

    # Swap src and dst: now [rsp + 16] = Stage 0 output, [rsp + 24] = next dst.
    mov     rax, [rsp + 16]
    mov     rdx, [rsp + 24]
    mov     [rsp + 16], rdx
    mov     [rsp + 24], rax

    # Check n == 8 (trailing radix-2), n == 16 (final radix-4 m=4), or n >= 32.
    mov     r8, [rsp + 8]
    cmp     r8, 8
    je      .Ln8_radix2
    cmp     r8, 16
    je      .Ln16_radix4_final

    # ---- Specialized m = 4 intermediate stage (n >= 32, q = n/16 >= 2 even) -
    # Hoist w1..w3 real/imag into zmm16..zmm21 once across all k blocks.
    mov     rax, [rsp + 32]             # twp
    vmovupd zmm4, [rax]
    vmovddup zmm16, zmm4                # w1_r
    vpermilpd zmm17, zmm4, 0xFF         # w1_i
    vmovupd zmm4, [rax + 64]
    vmovddup zmm18, zmm4                # w2_r
    vpermilpd zmm19, zmm4, 0xFF         # w2_i
    vmovupd zmm4, [rax + 128]
    vmovddup zmm20, zmm4                # w3_r
    vpermilpd zmm21, zmm4, 0xFF         # w3_i

    mov     r10, r8
    shl     r10, 2                      # quarter_bytes = (n / 4) * 16 = n * 4
    mov     rdi, [rsp + 16]             # pa = src
    lea     rsi, [rdi + r10]            # pb
    lea     rdx, [rsi + r10]            # pc
    lea     rcx, [rdx + r10]            # pd
    mov     r12, [rsp + 24]             # dst
    mov     rbx, r8
    shr     rbx, 5                      # (n / 16) / 2 >= 1 (2x unrolled over k)

.p2align 4
.Lm4_mid_k2:
    # Block 0 (offsets +0)
    vmovupd zmm0, [rdi]                 # a0
    vmovupd zmm1, [rsi]                 # b0_0
    vmovupd zmm2, [rdx]                 # c0_0
    vmovupd zmm3, [rcx]                 # d0_0
    # Block 1 (offsets +64)
    vmovupd zmm22, [rdi + 64]           # a1
    vmovupd zmm23, [rsi + 64]           # b0_1
    vmovupd zmm24, [rdx + 64]           # c0_1
    vmovupd zmm25, [rcx + 64]           # d0_1

    # Complex multiplies for block 0
    vpermilpd zmm6, zmm1, 0x55
    vpermilpd zmm7, zmm2, 0x55
    vpermilpd zmm8, zmm3, 0x55
    vmulpd  zmm6, zmm6, zmm17
    vmulpd  zmm7, zmm7, zmm19
    vmulpd  zmm8, zmm8, zmm21
    vfmaddsub231pd zmm6, zmm1, zmm16    # b0
    vfmaddsub231pd zmm7, zmm2, zmm18    # c0
    vfmaddsub231pd zmm8, zmm3, zmm20    # d0

    # Complex multiplies for block 1
    vpermilpd zmm26, zmm23, 0x55
    vpermilpd zmm27, zmm24, 0x55
    vpermilpd zmm28, zmm25, 0x55
    vmulpd  zmm26, zmm26, zmm17
    vmulpd  zmm27, zmm27, zmm19
    vmulpd  zmm28, zmm28, zmm21
    vfmaddsub231pd zmm26, zmm23, zmm16  # b1
    vfmaddsub231pd zmm27, zmm24, zmm18  # c1
    vfmaddsub231pd zmm28, zmm25, zmm20  # d1

    # Butterfly 0
    vaddpd  zmm1, zmm0, zmm7            # t0
    vsubpd  zmm2, zmm0, zmm7            # t1
    vaddpd  zmm3, zmm6, zmm8            # t2
    vsubpd  zmm4, zmm6, zmm8            # t3
    vaddpd  zmm0, zmm1, zmm3            # y0
    vsubpd  zmm1, zmm1, zmm3            # y2
    vpermilpd zmm4, zmm4, 0x55
    vxorpd  zmm4, zmm4, zmm15
    vaddpd  zmm5, zmm2, zmm4            # y1
    vsubpd  zmm6, zmm2, zmm4            # y3

    # Butterfly 1
    vaddpd  zmm23, zmm22, zmm27         # t0
    vsubpd  zmm24, zmm22, zmm27         # t1
    vaddpd  zmm25, zmm26, zmm28         # t2
    vsubpd  zmm29, zmm26, zmm28         # t3
    vaddpd  zmm22, zmm23, zmm25         # y0
    vsubpd  zmm23, zmm23, zmm25         # y2
    vpermilpd zmm29, zmm29, 0x55
    vxorpd  zmm29, zmm29, zmm15
    vaddpd  zmm30, zmm24, zmm29         # y1
    vsubpd  zmm31, zmm24, zmm29         # y3

    vmovupd [r12], zmm0
    vmovupd [r12 + 64], zmm5
    vmovupd [r12 + 128], zmm1
    vmovupd [r12 + 192], zmm6
    vmovupd [r12 + 256], zmm22
    vmovupd [r12 + 320], zmm30
    vmovupd [r12 + 384], zmm23
    vmovupd [r12 + 448], zmm31

    add     rdi, 128
    add     rsi, 128
    add     rdx, 128
    add     rcx, 128
    add     r12, 512
    dec     rbx
    jnz     .Lm4_mid_k2

    # Advance twp by 3 * 64 = 192, set m = 16, swap src/dst.
    add     qword ptr [rsp + 32], 192
    mov     rbp, 16
    mov     rax, [rsp + 16]
    mov     rdx, [rsp + 24]
    mov     [rsp + 16], rdx
    mov     [rsp + 24], rax

# ---- Remaining radix-4 stages: m = 16, 64, ..., while 4*m <= n ------------
.Lradix4_stage_check:
    mov     r8, [rsp + 8]               # n
    lea     rax, [rbp * 4]              # 4 * m
    cmp     rax, r8
    ja      .Lcheck_radix2
    je      .Lradix4_final_stage

    # ---- Intermediate radix-4 stage (m >= 16, j_cnt = m/4 >= 4 even) ------
    mov     r10, r8
    shl     r10, 2                      # quarter_bytes = n * 4
    mov     r11, rbp
    shl     r11, 4                      # m_bytes = m * 16
    mov     [rsp + 48], r10
    mov     [rsp + 56], r11

    mov     rdi, [rsp + 16]             # pa = src
    lea     rax, [rdi + r10]
    mov     [rsp + 40], rax             # pa_end = src + quarter_bytes
    mov     r12, [rsp + 24]             # d0 = dst

.Lradix4_mid_k:
    mov     r10, [rsp + 48]             # quarter_bytes
    mov     r11, [rsp + 56]             # m_bytes
    lea     rsi, [rdi + r10]            # pb
    lea     rdx, [rsi + r10]            # pc
    lea     rcx, [rdx + r10]            # pd

    lea     r13, [r12 + r11]            # d1
    lea     r14, [r13 + r11]            # d2
    lea     r15, [r14 + r11]            # d3

    mov     rax, [rsp + 32]             # w1 = twp
    lea     r8, [rax + r11]             # w2 = twp + m_bytes
    lea     r9, [r8 + r11]              # w3 = twp + 2*m_bytes
    mov     rbx, rbp
    shr     rbx, 3                      # (m / 4) / 2 >= 2 (2x unrolled)

.p2align 4
.Lradix4_mid_j:
    # Half 0 (+0)
    vmovupd zmm0, [rdi]                 # a
    vmovupd zmm1, [rsi]                 # b0
    vmovupd zmm2, [rdx]                 # c0
    vmovupd zmm3, [rcx]                 # d0
    # Half 1 (+64)
    vmovupd zmm16, [rdi + 64]
    vmovupd zmm17, [rsi + 64]
    vmovupd zmm18, [rdx + 64]
    vmovupd zmm19, [rcx + 64]

    # b = b0 * w1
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

    # c = c0 * w2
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

    # d = d0 * w3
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

    # Butterfly 0
    vaddpd  zmm1, zmm0, zmm7            # t0
    vsubpd  zmm2, zmm0, zmm7            # t1
    vaddpd  zmm3, zmm6, zmm8            # t2
    vsubpd  zmm4, zmm6, zmm8            # t3
    # Butterfly 1
    vaddpd  zmm17, zmm16, zmm23
    vsubpd  zmm18, zmm16, zmm23
    vaddpd  zmm19, zmm22, zmm24
    vsubpd  zmm20, zmm22, zmm24

    vaddpd  zmm0, zmm1, zmm3            # y0
    vsubpd  zmm1, zmm1, zmm3            # y2
    vpermilpd zmm4, zmm4, 0x55
    vxorpd  zmm4, zmm4, zmm15
    vaddpd  zmm5, zmm2, zmm4            # y1
    vsubpd  zmm6, zmm2, zmm4            # y3

    vaddpd  zmm16, zmm17, zmm19
    vsubpd  zmm17, zmm17, zmm19
    vpermilpd zmm20, zmm20, 0x55
    vxorpd  zmm20, zmm20, zmm15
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

    # Advance twp by 3 * m_bytes, m *= 4, swap src/dst.
    mov     r11, [rsp + 56]
    lea     r10, [r11 + r11 * 2]
    add     [rsp + 32], r10
    shl     rbp, 2
    mov     rax, [rsp + 16]
    mov     rdx, [rsp + 24]
    mov     [rsp + 16], rdx
    mov     [rsp + 24], rax
    jmp     .Lradix4_stage_check

# ---- Final radix-4 stage for n == 16 (m == 4, single zmm butterfly) -------
.Ln16_radix4_final:
    mov     rdi, [rsp + 16]             # pa = src
    mov     r12, [rsp + 24]             # d0 = out
    mov     rax, [rsp + 32]             # w1 = twp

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
    vxorpd  zmm4, zmm4, zmm15
    vaddpd  zmm5, zmm2, zmm4
    vsubpd  zmm6, zmm2, zmm4

    vmulpd  zmm0, zmm0, zmm14
    vmulpd  zmm5, zmm5, zmm14
    vmulpd  zmm1, zmm1, zmm14
    vmulpd  zmm6, zmm6, zmm14

    vmovupd [r12], zmm0
    vmovupd [r12 + 64], zmm5
    vmovupd [r12 + 128], zmm1
    vmovupd [r12 + 192], zmm6
    jmp     .Ldone

# ---- Final radix-4 stage (m >= 16, 4*m == n, fused scale & inv) -----------
.Lradix4_final_stage:
    mov     r11, rbp
    shl     r11, 4                      # m_bytes = (n / 4) * 16
    mov     rdi, [rsp + 16]             # pa = src
    lea     rsi, [rdi + r11]            # pb
    lea     rdx, [rsi + r11]            # pc
    lea     rcx, [rdx + r11]            # pd

    mov     r12, [rsp + 24]             # d0 = dst (= out)
    lea     r13, [r12 + r11]            # d1
    lea     r14, [r13 + r11]            # d2
    lea     r15, [r14 + r11]            # d3

    mov     rax, [rsp + 32]             # w1
    lea     r8, [rax + r11]             # w2
    lea     r9, [r8 + r11]              # w3
    mov     rbx, rbp
    shr     rbx, 3                      # (m / 4) / 2 >= 2 (2x unrolled)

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
    vxorpd  zmm4, zmm4, zmm15
    vaddpd  zmm5, zmm2, zmm4
    vsubpd  zmm6, zmm2, zmm4

    vaddpd  zmm16, zmm17, zmm19
    vsubpd  zmm17, zmm17, zmm19
    vpermilpd zmm20, zmm20, 0x55
    vxorpd  zmm20, zmm20, zmm15
    vaddpd  zmm21, zmm18, zmm20
    vsubpd  zmm22, zmm18, zmm20

    vmulpd  zmm0, zmm0, zmm14
    vmulpd  zmm5, zmm5, zmm14
    vmulpd  zmm1, zmm1, zmm14
    vmulpd  zmm6, zmm6, zmm14
    vmulpd  zmm16, zmm16, zmm14
    vmulpd  zmm21, zmm21, zmm14
    vmulpd  zmm17, zmm17, zmm14
    vmulpd  zmm22, zmm22, zmm14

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

# ---- Trailing radix-2 stage for n == 8 (m == 4, single zmm butterfly) -----
.Ln8_radix2:
    mov     rdi, [rsp + 16]             # pa = src
    mov     r12, [rsp + 24]             # d0 = out
    mov     rax, [rsp + 32]             # w1 = twp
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
    vmulpd  zmm2, zmm2, zmm14
    vmulpd  zmm3, zmm3, zmm14
    vmovupd [r12], zmm2
    vmovupd [r12 + 64], zmm3
    jmp     .Ldone

# ---- Optional trailing radix-2 stage (m == n / 2 >= 16, 2x unrolled) ------
.Lcheck_radix2:
    cmp     rbp, [rsp + 8]
    jae     .Ldone

    mov     r11, rbp
    shl     r11, 4                      # m_bytes = (n / 2) * 16
    mov     rdi, [rsp + 16]             # pa = src
    lea     rsi, [rdi + r11]            # pb = src + m_bytes
    mov     r12, [rsp + 24]             # d0 = dst (= out)
    lea     r13, [r12 + r11]            # d1 = dst + m_bytes
    mov     rax, [rsp + 32]             # w1 = twp
    mov     rbx, rbp
    shr     rbx, 3                      # (m / 4) / 2 >= 2 (2x unrolled)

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
    vmulpd  zmm2, zmm2, zmm14
    vmulpd  zmm3, zmm3, zmm14
    vmulpd  zmm18, zmm18, zmm14
    vmulpd  zmm19, zmm19, zmm14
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
    add     rsp, 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

.size fft_inexact_c128, .-fft_inexact_c128
.section .note.GNU-stack,"",@progbits
