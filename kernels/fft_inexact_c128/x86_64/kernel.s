.intel_syntax noprefix
# fft_inexact_c128 — x86-64 AVX2+FMA (x86-64-v3) clean-room leaf kernel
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
#   when log2(n) is odd. Processes two interleaved complex128 elements per
#   256-bit YMM register (`[re0, im0, re1, im1]`), using `vpermilpd` + `vmulpd`
#   + `vfmaddsub231pd` for complex multiplication and `vpermilpd` + `vxorpd`
#   for `-i` rotation.
#   Stage 0 checks IEEE-754 exponent bits via integer AVX2 (`vpand` + `vpmaxud`)
#   without touching FP flags; any component with biased exponent >= 0x700
#   (|v| >= 2^769, inf, or any NaN) returns HK_KERNEL_DECLINED (-1).
#
# Runs vzeroupper before every ret that executes after touching any ymm register.
# Uses only x86-64-v3 instructions. No external calls, no writable data.

.section .rodata
.p2align 5
.Lconst_abs_hi:
    .long 0x00000000, 0x7FFFFFFF, 0x00000000, 0x7FFFFFFF
    .long 0x00000000, 0x7FFFFFFF, 0x00000000, 0x7FFFFFFF
.Lconst_conj:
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
    vpand   ymm2, ymm1, [rip + .Lconst_abs_hi]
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
    vmovdqa ymm5, [rip + .Lconst_abs_hi]
    vpand   ymm3, ymm1, ymm5
    vpand   ymm4, ymm2, ymm5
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
    # t0_t2 = [a+c, b+d], t1_t3 = [a-c, b-d]
    vaddpd  ymm3, ymm1, ymm2            # low=t0, high=t2
    vsubpd  ymm4, ymm1, ymm2            # low=t1, high=t3
    vextractf128 xmm5, ymm3, 1          # t2
    vextractf128 xmm8, ymm4, 1          # t3
    # y0 = t0 + t2, y2 = t0 - t2
    vaddpd  xmm9, xmm3, xmm5            # y0
    vsubpd  xmm10, xmm3, xmm5           # y2
    # y1 = t1 - i*t3, y3 = t1 + i*t3
    vpermilpd xmm8, xmm8, 0x5           # [t3_i, t3_r]
    vxorpd  xmm8, xmm8, xmm6            # [t3_i, -t3_r] = -i*t3
    vaddpd  xmm11, xmm4, xmm8           # y1
    vsubpd  xmm12, xmm4, xmm8           # y3
    # Pack [y0, y1] and [y2, y3], apply scale+conj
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

# ---- n >= 8 (always >= 2 stages, q0 = n/4 >= 2 is even) -------------------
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
    #   [rsp + 40] = pa_end (for mid loop)
    #   [rsp + 48] = quarter_bytes
    #   [rsp + 56] = m_bytes
    mov     [rsp + 8], r8               # n
    mov     [rsp + 32], rsi             # twp
    xor     eax, eax
    test    r9, r9
    setg    al
    mov     [rsp + 0], rax              # inv

    # ymm15 = [0.0, -0.0, 0.0, -0.0] (conjugation / -i rotation mask)
    # ymm14 = [scale, inv ? -scale : scale, scale, inv ? -scale : scale]
    vmovapd ymm15, [rip + .Lconst_conj]
    vbroadcastsd ymm14, xmm0
    test    rax, rax
    jz      .Lscale_ready
    vxorpd  ymm14, ymm14, ymm15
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

    # ---- Stage 0: radix-4, m = 1, q0 = n / 4 (even, >= 2) -----------------
    # ymm12 = .Lconst_abs_hi, ymm13 = running max_hi, ymm11 = input conj mask
    vmovdqa ymm12, [rip + .Lconst_abs_hi]
    vpxor   ymm13, ymm13, ymm13
    vpxor   ymm11, ymm11, ymm11
    test    rax, rax
    jz      .Lstage0_mask_ready
    vmovapd ymm11, ymm15
.Lstage0_mask_ready:

    mov     r10, r8
    shr     r10, 2                      # q0 = n / 4
    mov     r12, r10
    shl     r12, 4                      # q0_bytes = q0 * 16
    mov     r13, rdi                    # pa = x
    lea     r14, [r13 + r12]            # pb = x + q0
    lea     r15, [r14 + r12]            # pc = x + 2*q0
    lea     rbx, [r15 + r12]            # pd = x + 3*q0
    mov     rbp, r11                    # dst_ptr = dst
    shr     r10, 1                      # loop_cnt = q0 / 2 (>= 1)

.p2align 4
.Lstage0_loop:
    vmovupd ymm0, [r13]
    vmovupd ymm1, [r14]
    vmovupd ymm2, [r15]
    vmovupd ymm3, [rbx]

    # Exponent check without touching FP flags.
    vpand   ymm4, ymm0, ymm12
    vpand   ymm5, ymm1, ymm12
    vpand   ymm6, ymm2, ymm12
    vpand   ymm7, ymm3, ymm12
    vpmaxud ymm4, ymm4, ymm5
    vpmaxud ymm6, ymm6, ymm7
    vpmaxud ymm4, ymm4, ymm6
    vpmaxud ymm13, ymm13, ymm4

    # Branchless input conjugation for inverse FFT.
    vxorpd  ymm0, ymm0, ymm11
    vxorpd  ymm1, ymm1, ymm11
    vxorpd  ymm2, ymm2, ymm11
    vxorpd  ymm3, ymm3, ymm11

    # Radix-4 butterfly:
    vaddpd  ymm4, ymm0, ymm2            # t0 = a + c
    vsubpd  ymm5, ymm0, ymm2            # t1 = a - c
    vaddpd  ymm6, ymm1, ymm3            # t2 = b + d
    vsubpd  ymm7, ymm1, ymm3            # t3 = b - d

    vaddpd  ymm0, ymm4, ymm6            # y0 = t0 + t2
    vsubpd  ymm2, ymm4, ymm6            # y2 = t0 - t2
    vpermilpd ymm7, ymm7, 0x5           # [t3_i, t3_r, ...]
    vxorpd  ymm7, ymm7, ymm15           # [t3_i, -t3_r, ...] = -i*t3
    vaddpd  ymm1, ymm5, ymm7            # y1 = t1 - i*t3
    vsubpd  ymm3, ymm5, ymm7            # y3 = t1 + i*t3

    # Transpose 2 butterflies and store 8 contiguous complex128 (128 bytes).
    vperm2f128 ymm4, ymm0, ymm1, 0x20   # [y0[0], y1[0]]
    vperm2f128 ymm5, ymm2, ymm3, 0x20   # [y2[0], y3[0]]
    vperm2f128 ymm6, ymm0, ymm1, 0x31   # [y0[1], y1[1]]
    vperm2f128 ymm7, ymm2, ymm3, 0x31   # [y2[1], y3[1]]
    vmovupd [rbp], ymm4
    vmovupd [rbp + 32], ymm5
    vmovupd [rbp + 64], ymm6
    vmovupd [rbp + 96], ymm7

    add     r13, 32
    add     r14, 32
    add     r15, 32
    add     rbx, 32
    add     rbp, 128
    dec     r10
    jnz     .Lstage0_loop

    # Collapse ymm13 max exponent and decline if >= 0x70000000.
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

    # ---- Remaining radix-4 stages: m = 4, 16, ..., while 4*m <= n ----------
    # rbp holds m across stages.
    mov     rbp, 4

.Lradix4_stage_check:
    mov     r8, [rsp + 8]               # n
    lea     rax, [rbp * 4]              # 4 * m
    cmp     rax, r8
    ja      .Lcheck_radix2
    je      .Lradix4_final_stage

    # ---- Intermediate radix-4 stage (4 * m < n, no scaling) ---------------
    # quarter_bytes = (n / 4) * 16 = n * 4
    # m_bytes = m * 16
    mov     r10, r8
    shl     r10, 2                      # quarter_bytes
    mov     r11, rbp
    shl     r11, 4                      # m_bytes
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
    shr     rbx, 1                      # j_cnt = m / 2 (>= 2)

.p2align 4
.Lradix4_mid_j:
    vmovupd ymm0, [rdi]                 # a
    vmovupd ymm1, [rsi]                 # b0
    vmovupd ymm2, [rdx]                 # c0
    vmovupd ymm3, [rcx]                 # d0

    # b = b0 * w1 -> ymm1
    vmovupd ymm4, [rax]
    vmovddup ymm5, ymm4                 # [w1r, w1r, w1r, w1r]
    vpermilpd ymm4, ymm4, 0xF           # [w1i, w1i, w1i, w1i]
    vpermilpd ymm6, ymm1, 0x5           # [b0i, b0r, ...]
    vmulpd  ymm6, ymm6, ymm4
    vfmaddsub231pd ymm6, ymm1, ymm5     # b in ymm6

    # c = c0 * w2 -> ymm7
    vmovupd ymm4, [r8]
    vmovddup ymm5, ymm4
    vpermilpd ymm4, ymm4, 0xF
    vpermilpd ymm7, ymm2, 0x5
    vmulpd  ymm7, ymm7, ymm4
    vfmaddsub231pd ymm7, ymm2, ymm5     # c in ymm7

    # d = d0 * w3 -> ymm8
    vmovupd ymm4, [r9]
    vmovddup ymm5, ymm4
    vpermilpd ymm4, ymm4, 0xF
    vpermilpd ymm8, ymm3, 0x5
    vmulpd  ymm8, ymm8, ymm4
    vfmaddsub231pd ymm8, ymm3, ymm5     # d in ymm8

    # Radix-4 butterfly:
    vaddpd  ymm1, ymm0, ymm7            # t0 = a + c
    vsubpd  ymm2, ymm0, ymm7            # t1 = a - c
    vaddpd  ymm3, ymm6, ymm8            # t2 = b + d
    vsubpd  ymm4, ymm6, ymm8            # t3 = b - d

    vaddpd  ymm0, ymm1, ymm3            # y0
    vsubpd  ymm1, ymm1, ymm3            # y2
    vpermilpd ymm4, ymm4, 0x5
    vxorpd  ymm4, ymm4, ymm15           # -i * t3
    vaddpd  ymm5, ymm2, ymm4            # y1
    vsubpd  ymm6, ymm2, ymm4            # y3

    vmovupd [r12], ymm0
    vmovupd [r13], ymm5
    vmovupd [r14], ymm1
    vmovupd [r15], ymm6

    add     rdi, 32
    add     rsi, 32
    add     rdx, 32
    add     rcx, 32
    add     r12, 32
    add     r13, 32
    add     r14, 32
    add     r15, 32
    add     rax, 32
    add     r8, 32
    add     r9, 32
    dec     rbx
    jnz     .Lradix4_mid_j

    # rdi has advanced by m_bytes; r15 has advanced to d0 + 4*m_bytes.
    mov     r12, r15
    cmp     rdi, [rsp + 40]
    jb      .Lradix4_mid_k

    # Advance twp by 3 * m_bytes, m *= 4, swap src/dst.
    mov     r11, [rsp + 56]
    lea     r10, [r11 + r11 * 2]        # 3 * m_bytes
    add     [rsp + 32], r10
    shl     rbp, 2
    mov     rax, [rsp + 16]
    mov     rdx, [rsp + 24]
    mov     [rsp + 16], rdx
    mov     [rsp + 24], rax
    jmp     .Lradix4_stage_check

# ---- Final radix-4 stage (4 * m == n, q == 1, fused scale & inv) ----------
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
    shr     rbx, 1                      # j_cnt = m / 2

.p2align 4
.Lradix4_final_j:
    vmovupd ymm0, [rdi]
    vmovupd ymm1, [rsi]
    vmovupd ymm2, [rdx]
    vmovupd ymm3, [rcx]

    vmovupd ymm4, [rax]
    vmovddup ymm5, ymm4
    vpermilpd ymm4, ymm4, 0xF
    vpermilpd ymm6, ymm1, 0x5
    vmulpd  ymm6, ymm6, ymm4
    vfmaddsub231pd ymm6, ymm1, ymm5

    vmovupd ymm4, [r8]
    vmovddup ymm5, ymm4
    vpermilpd ymm4, ymm4, 0xF
    vpermilpd ymm7, ymm2, 0x5
    vmulpd  ymm7, ymm7, ymm4
    vfmaddsub231pd ymm7, ymm2, ymm5

    vmovupd ymm4, [r9]
    vmovddup ymm5, ymm4
    vpermilpd ymm4, ymm4, 0xF
    vpermilpd ymm8, ymm3, 0x5
    vmulpd  ymm8, ymm8, ymm4
    vfmaddsub231pd ymm8, ymm3, ymm5

    vaddpd  ymm1, ymm0, ymm7            # t0
    vsubpd  ymm2, ymm0, ymm7            # t1
    vaddpd  ymm3, ymm6, ymm8            # t2
    vsubpd  ymm4, ymm6, ymm8            # t3

    vaddpd  ymm0, ymm1, ymm3            # y0
    vsubpd  ymm1, ymm1, ymm3            # y2
    vpermilpd ymm4, ymm4, 0x5
    vxorpd  ymm4, ymm4, ymm15           # -i * t3
    vaddpd  ymm5, ymm2, ymm4            # y1
    vsubpd  ymm6, ymm2, ymm4            # y3

    vmulpd  ymm0, ymm0, ymm14
    vmulpd  ymm5, ymm5, ymm14
    vmulpd  ymm1, ymm1, ymm14
    vmulpd  ymm6, ymm6, ymm14

    vmovupd [r12], ymm0
    vmovupd [r13], ymm5
    vmovupd [r14], ymm1
    vmovupd [r15], ymm6

    add     rdi, 32
    add     rsi, 32
    add     rdx, 32
    add     rcx, 32
    add     r12, 32
    add     r13, 32
    add     r14, 32
    add     r15, 32
    add     rax, 32
    add     r8, 32
    add     r9, 32
    dec     rbx
    jnz     .Lradix4_final_j

    jmp     .Ldone

# ---- Optional trailing radix-2 stage (m == n / 2, q == 1) -----------------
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
    shr     rbx, 1                      # j_cnt = m / 2 (>= 2)

.p2align 4
.Lradix2_j:
    vmovupd ymm0, [rdi]                 # a
    vmovupd ymm1, [rsi]                 # b0
    vmovupd ymm4, [rax]                 # w1
    vmovddup ymm5, ymm4
    vpermilpd ymm4, ymm4, 0xF
    vpermilpd ymm6, ymm1, 0x5
    vmulpd  ymm6, ymm6, ymm4
    vfmaddsub231pd ymm6, ymm1, ymm5     # b = b0 * w1

    vaddpd  ymm2, ymm0, ymm6            # y0
    vsubpd  ymm3, ymm0, ymm6            # y1
    vmulpd  ymm2, ymm2, ymm14
    vmulpd  ymm3, ymm3, ymm14
    vmovupd [r12], ymm2
    vmovupd [r13], ymm3

    add     rdi, 32
    add     rsi, 32
    add     r12, 32
    add     r13, 32
    add     rax, 32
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
