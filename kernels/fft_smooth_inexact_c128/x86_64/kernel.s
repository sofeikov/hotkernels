.intel_syntax noprefix
# fft_smooth_inexact_c128 — x86-64 AVX2+FMA (x86-64-v3) mixed-radix 2-3-4-5 kernel
#
# Prototype:
#   size_t fft_smooth_inexact_c128(
#       const double _Complex *x,      # rdi: read-only input, n complex128
#       const double _Complex *tw,     # rsi: read-only stage-packed twiddles, n complex128
#       double _Complex *out,          # rdx: output buffer, n complex128
#       double _Complex *scratch,      # rcx: working buffer, n complex128
#       size_t n,                      # r8:  2-3-5 smooth length in [1, 1_048_576]
#       int64_t direction,             # r9:  < 0 forward FFT, > 0 inverse FFT
#       double scale                   # xmm0: real output scale factor
#   );
#
# Algorithm:
#   Out-of-place auto-sorting Stockham mixed-radix FFT factoring `n`
#   deterministically as all radix-4 stages, optional radix-2, all radix-3,
#   then all radix-5. Stage 0 uses trivial unit twiddles and checks raw
#   IEEE-754 exponent bits via integer AVX2 (`vpand` + `vpmaxud`) without
#   touching FP flags, returning HK_KERNEL_DECLINED (-1) when any component
#   has biased exponent >= 0x700 (|v| >= 2^769, inf, or any NaN).
#
# Runs vzeroupper before every ret that executes after touching ymm registers.
# Uses only x86-64-v3 instructions. No external calls, no writable data.

.section .rodata
.p2align 5
.Lconst_abs_hi:
    .long 0x00000000, 0x7FFFFFFF, 0x00000000, 0x7FFFFFFF
    .long 0x00000000, 0x7FFFFFFF, 0x00000000, 0x7FFFFFFF
.Lconst_conj:
    .quad 0x0000000000000000, 0x8000000000000000
    .quad 0x0000000000000000, 0x8000000000000000
.Lconst_ones:
    .double 1.0, 1.0, 1.0, 1.0
.Lconst_neg_half:
    .double -0.5, -0.5, -0.5, -0.5
.Lconst_s3_sign:
    .double 0.8660254037844386467637231707529361834714
    .double -0.8660254037844386467637231707529361834714
    .double 0.8660254037844386467637231707529361834714
    .double -0.8660254037844386467637231707529361834714
.Lconst_half_s:
    .double 0.5
.Lconst_s3_s:
    .double 0.8660254037844386467637231707529361834714
.Lconst_c51:
    .double 0.3090169943749474241022934171828190588602
.Lconst_c52:
    .double -0.8090169943749474241022934171828190588602
.Lconst_s51:
    .double 0.9510565162951535721164393333793821434057
.Lconst_s52:
    .double 0.5877852522924731291687059546390727685977

.text
.globl fft_smooth_inexact_c128
.type fft_smooth_inexact_c128, @function
.p2align 4

fft_smooth_inexact_c128:
    cmp     r8, 1
    jne     .Lnot_n1

# ---- n == 1 ---------------------------------------------------------------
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

.Ldecline_nosave:
    mov     rax, -1
    ret

# ---- n >= 2 ---------------------------------------------------------------
.Lnot_n1:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 152

    # Stack locals (rsp + 152 + 48 + 8 = rsp + 208, 16B aligned):
    #   [rsp + 0]   = x
    #   [rsp + 8]   = twp
    #   [rsp + 16]  = out
    #   [rsp + 24]  = scratch
    #   [rsp + 32]  = n
    #   [rsp + 40]  = inv (0 or 1)
    #   [rsp + 48]  = scale (double)
    #   [rsp + 56]  = src
    #   [rsp + 64]  = dst
    #   [rsp + 72]  = stages
    #   [rsp + 80]  = m
    #   [rsp + 88]  = s
    #   [rsp + 96..119] = radices[24]
    #   [rsp + 120] = q_cnt
    #   [rsp + 128] = q_m_bytes
    #   [rsp + 136] = m_bytes

    mov     [rsp + 0], rdi
    mov     [rsp + 8], rsi
    mov     [rsp + 16], rdx
    mov     [rsp + 24], rcx
    mov     [rsp + 32], r8
    xor     eax, eax
    test    r9, r9
    setg    al
    mov     [rsp + 40], rax             # inv
    vmovsd  [rsp + 48], xmm0            # scale

    # Factor n deterministically into radices[0..stages-1].
    lea     r10, [rsp + 96]
    xor     r11d, r11d                  # stages = 0
    mov     rax, r8                     # rem = n

.Lfac4:
    test    rax, 3
    jnz     .Lfac2
    mov     BYTE PTR [r10 + r11], 4
    inc     r11
    shr     rax, 2
    jmp     .Lfac4
.Lfac2:
    test    rax, 1
    jnz     .Lfac3_init
    mov     BYTE PTR [r10 + r11], 2
    inc     r11
    shr     rax, 1
.Lfac3_init:
    mov     rbx, 3
.Lfac3:
    mov     rcx, rax
    xor     edx, edx
    div     rbx
    test    rdx, rdx
    jnz     .Lfac5_init
    mov     BYTE PTR [r10 + r11], 3
    inc     r11
    jmp     .Lfac3
.Lfac5_init:
    mov     rax, rcx
    mov     rbx, 5
.Lfac5:
    cmp     rax, 1
    je      .Lfac_done
    xor     edx, edx
    div     rbx
    mov     BYTE PTR [r10 + r11], 5
    inc     r11
    jmp     .Lfac5

.Lfac_done:
    mov     [rsp + 72], r11             # stages
    mov     rdx, [rsp + 16]             # out
    mov     rcx, [rsp + 24]             # scratch
    test    r11, 1
    mov     r12, rcx                    # dst if even
    mov     r13, rdx                    # src if even
    cmovnz  r12, rdx                    # dst = out if odd
    cmovnz  r13, rcx                    # src = scratch if odd
    mov     [rsp + 64], r12             # dst
    mov     [rsp + 56], r13             # src

    movzx   ebp, BYTE PTR [rsp + 96]    # r0 = radices[0]
    mov     [rsp + 80], rbp             # m = r0 (after Stage 0)

    # Check fast vectorized Stage 0 path: r0 == 4, stages >= 2, (n / 4) even.
    cmp     ebp, 4
    jne     .Lstage0_scan_exp
    cmp     r11, 2
    jb      .Lstage0_scan_exp
    mov     r10, r8
    shr     r10, 2                      # q0 = n / 4
    test    r10, 1
    jnz     .Lstage0_scan_exp

# ---- Fast vectorized Stage 0 (r0 == 4, q0 even, stages >= 2) --------------
    vmovapd ymm15, [rip + .Lconst_conj]
    vmovdqa ymm12, [rip + .Lconst_abs_hi]
    vpxor   ymm13, ymm13, ymm13
    vpxor   ymm11, ymm11, ymm11
    cmp     QWORD PTR [rsp + 40], 0
    je      .Lf0_conj_ready
    vmovapd ymm11, ymm15
.Lf0_conj_ready:
    mov     rax, r10
    shl     rax, 4                      # q0_bytes = q0 * 16
    mov     rdi, [rsp + 0]              # pa = x
    lea     rsi, [rdi + rax]            # pb
    lea     rdx, [rsi + rax]            # pc
    lea     rcx, [rdx + rax]            # pd
    mov     rbp, r12                    # dst_ptr = dst
    shr     r10, 1                      # loop_cnt = q0 / 2 >= 1

.p2align 4
.Lf0_loop:
    vmovupd ymm0, [rdi]
    vmovupd ymm1, [rsi]
    vmovupd ymm2, [rdx]
    vmovupd ymm3, [rcx]

    vpand   ymm4, ymm0, ymm12
    vpand   ymm5, ymm1, ymm12
    vpand   ymm6, ymm2, ymm12
    vpand   ymm7, ymm3, ymm12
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

    vaddpd  ymm0, ymm4, ymm6
    vsubpd  ymm2, ymm4, ymm6
    vpermilpd ymm7, ymm7, 0x5
    vxorpd  ymm7, ymm7, ymm15
    vaddpd  ymm1, ymm5, ymm7
    vsubpd  ymm3, ymm5, ymm7

    vperm2f128 ymm4, ymm0, ymm1, 0x20
    vperm2f128 ymm5, ymm2, ymm3, 0x20
    vperm2f128 ymm6, ymm0, ymm1, 0x31
    vperm2f128 ymm7, ymm2, ymm3, 0x31
    vmovupd [rbp], ymm4
    vmovupd [rbp + 32], ymm5
    vmovupd [rbp + 64], ymm6
    vmovupd [rbp + 96], ymm7

    add     rdi, 32
    add     rsi, 32
    add     rdx, 32
    add     rcx, 32
    add     rbp, 128
    dec     r10
    jnz     .Lf0_loop

    vextracti128 xmm4, ymm13, 1
    vpmaxud xmm13, xmm13, xmm4
    vpshufd xmm4, xmm13, 0x4E
    vpmaxud xmm13, xmm13, xmm4
    vpshufd xmm4, xmm13, 0xB1
    vpmaxud xmm13, xmm13, xmm4
    vmovd   eax, xmm13
    cmp     eax, 0x70000000
    jae     .Ldecline
    jmp     .Lstage0_done

# ---- Generic Stage 0 exponent scan + dispatch -----------------------------
.Lstage0_scan_exp:
    vmovdqa ymm12, [rip + .Lconst_abs_hi]
    vpxor   ymm13, ymm13, ymm13
    mov     rdi, [rsp + 0]              # x
    mov     rax, r8
    shr     rax, 1                      # n / 2 pairs
    test    rax, rax
    jz      .Lscan_tail
.p2align 4
.Lscan_loop:
    vmovupd ymm0, [rdi]
    vpand   ymm1, ymm0, ymm12
    vpmaxud ymm13, ymm13, ymm1
    add     rdi, 32
    dec     rax
    jnz     .Lscan_loop
.Lscan_tail:
    test    r8, 1
    jz      .Lscan_check
    vmovupd xmm0, [rdi]
    vpand   xmm1, xmm0, xmm12
    vpmaxud ymm13, ymm13, ymm1
.Lscan_check:
    vextracti128 xmm4, ymm13, 1
    vpmaxud xmm13, xmm13, xmm4
    vpshufd xmm4, xmm13, 0x4E
    vpmaxud xmm13, xmm13, xmm4
    vpshufd xmm4, xmm13, 0xB1
    vpmaxud xmm13, xmm13, xmm4
    vmovd   eax, xmm13
    cmp     eax, 0x70000000
    jae     .Ldecline

    # Prepare xmm14 = [sr, si], xmm15 = .Lconst_conj, xmm11 = in_conj_mask.
    vmovapd xmm15, [rip + .Lconst_conj]
    vpxor   xmm11, xmm11, xmm11
    cmp     QWORD PTR [rsp + 40], 0
    je      .Ls0_conj_ok
    vmovapd xmm11, xmm15
.Ls0_conj_ok:
    cmp     QWORD PTR [rsp + 72], 1     # stages == 1 ?
    je      .Ls0_single_scale
    vmovapd xmm14, [rip + .Lconst_ones]
    jmp     .Ls0_dispatch
.Ls0_single_scale:
    vmovddup xmm14, QWORD PTR [rsp + 48]
    vxorpd  xmm14, xmm14, xmm11

.Ls0_dispatch:
    mov     rax, r8
    xor     edx, edx
    div     rbp                         # q0 = n / r0
    mov     r10, rax                    # q0
    shl     rax, 4                      # q0_bytes = q0 * 16
    mov     rdi, [rsp + 0]              # pa = x
    mov     r12, [rsp + 64]             # dst_ptr = dst

    cmp     ebp, 4
    je      .Ls0_r4
    cmp     ebp, 2
    je      .Ls0_r2
    cmp     ebp, 3
    je      .Ls0_r3
    jmp     .Ls0_r5

.Ls0_r4:
    lea     rsi, [rdi + rax]
    lea     rdx, [rsi + rax]
    lea     rcx, [rdx + rax]
.Ls0_r4_k:
    vmovupd xmm0, [rdi]
    vmovupd xmm1, [rsi]
    vmovupd xmm2, [rdx]
    vmovupd xmm3, [rcx]
    vxorpd  xmm0, xmm0, xmm11
    vxorpd  xmm1, xmm1, xmm11
    vxorpd  xmm2, xmm2, xmm11
    vxorpd  xmm3, xmm3, xmm11
    vaddpd  xmm4, xmm0, xmm2
    vsubpd  xmm5, xmm0, xmm2
    vaddpd  xmm6, xmm1, xmm3
    vsubpd  xmm7, xmm1, xmm3
    vaddpd  xmm0, xmm4, xmm6
    vsubpd  xmm2, xmm4, xmm6
    vpermilpd xmm7, xmm7, 0x1
    vxorpd  xmm7, xmm7, xmm15
    vaddpd  xmm1, xmm5, xmm7
    vsubpd  xmm3, xmm5, xmm7
    vmulpd  xmm0, xmm0, xmm14
    vmulpd  xmm1, xmm1, xmm14
    vmulpd  xmm2, xmm2, xmm14
    vmulpd  xmm3, xmm3, xmm14
    vmovupd [r12], xmm0
    vmovupd [r12 + 16], xmm1
    vmovupd [r12 + 32], xmm2
    vmovupd [r12 + 48], xmm3
    add     rdi, 16
    add     rsi, 16
    add     rdx, 16
    add     rcx, 16
    add     r12, 64
    dec     r10
    jnz     .Ls0_r4_k
    jmp     .Lstage0_done

.Ls0_r2:
    lea     rsi, [rdi + rax]
.Ls0_r2_k:
    vmovupd xmm0, [rdi]
    vmovupd xmm1, [rsi]
    vxorpd  xmm0, xmm0, xmm11
    vxorpd  xmm1, xmm1, xmm11
    vaddpd  xmm2, xmm0, xmm1
    vsubpd  xmm3, xmm0, xmm1
    vmulpd  xmm2, xmm2, xmm14
    vmulpd  xmm3, xmm3, xmm14
    vmovupd [r12], xmm2
    vmovupd [r12 + 16], xmm3
    add     rdi, 16
    add     rsi, 16
    add     r12, 32
    dec     r10
    jnz     .Ls0_r2_k
    jmp     .Lstage0_done

.Ls0_r3:
    vmovddup xmm13, [rip + .Lconst_neg_half]
    vmovupd xmm12, [rip + .Lconst_s3_sign]
    lea     rsi, [rdi + rax]
    lea     rdx, [rsi + rax]
.Ls0_r3_k:
    vmovupd xmm0, [rdi]
    vmovupd xmm1, [rsi]
    vmovupd xmm2, [rdx]
    vxorpd  xmm0, xmm0, xmm11
    vxorpd  xmm1, xmm1, xmm11
    vxorpd  xmm2, xmm2, xmm11
    vaddpd  xmm3, xmm1, xmm2            # t1
    vsubpd  xmm4, xmm1, xmm2            # t2
    vaddpd  xmm5, xmm0, xmm3            # y0
    vmulpd  xmm5, xmm5, xmm14
    vmovupd [r12], xmm5
    vmovapd xmm6, xmm0
    vfmadd231pd xmm6, xmm3, xmm13       # m1 = x0 - 0.5*t1
    vpermilpd xmm4, xmm4, 0x1
    vmulpd  xmm4, xmm4, xmm12           # m2 = s3 * (-i * t2)
    vaddpd  xmm7, xmm6, xmm4
    vsubpd  xmm8, xmm6, xmm4
    vmulpd  xmm7, xmm7, xmm14
    vmulpd  xmm8, xmm8, xmm14
    vmovupd [r12 + 16], xmm7
    vmovupd [r12 + 32], xmm8
    add     rdi, 16
    add     rsi, 16
    add     rdx, 16
    add     r12, 48
    dec     r10
    jnz     .Ls0_r3_k
    jmp     .Lstage0_done

.Ls0_r5:
    vmovddup xmm8, [rip + .Lconst_c51]
    vmovddup xmm9, [rip + .Lconst_c52]
    vmovddup xmm10, [rip + .Lconst_s51]
    vmovddup xmm12, [rip + .Lconst_s52]
    lea     rsi, [rdi + rax]
    lea     rdx, [rsi + rax]
    lea     rcx, [rdx + rax]
    lea     r8, [rcx + rax]
.Ls0_r5_k:
    vmovupd xmm0, [rdi]
    vmovupd xmm1, [rsi]
    vmovupd xmm2, [rdx]
    vmovupd xmm3, [rcx]
    vmovupd xmm4, [r8]
    vxorpd  xmm0, xmm0, xmm11
    vxorpd  xmm1, xmm1, xmm11
    vxorpd  xmm2, xmm2, xmm11
    vxorpd  xmm3, xmm3, xmm11
    vxorpd  xmm4, xmm4, xmm11

    vaddpd  xmm5, xmm1, xmm4            # t1
    vsubpd  xmm1, xmm1, xmm4            # t3
    vaddpd  xmm6, xmm2, xmm3            # t2
    vsubpd  xmm2, xmm2, xmm3            # t4

    vaddpd  xmm7, xmm5, xmm6
    vaddpd  xmm7, xmm0, xmm7            # y0
    vmulpd  xmm7, xmm7, xmm14
    vmovupd [r12], xmm7

    vmovapd xmm3, xmm0
    vfmadd231pd xmm3, xmm5, xmm8
    vfmadd231pd xmm3, xmm6, xmm9        # r1

    vmovapd xmm4, xmm0
    vfmadd231pd xmm4, xmm5, xmm9
    vfmadd231pd xmm4, xmm6, xmm8        # r2

    vmulpd  xmm5, xmm1, xmm10
    vfmadd231pd xmm5, xmm2, xmm12
    vpermilpd xmm5, xmm5, 0x1
    vxorpd  xmm5, xmm5, xmm15           # i1

    vmulpd  xmm6, xmm2, xmm10
    vfmsub231pd xmm6, xmm1, xmm12       # s52*t3 - s51*t4
    vpermilpd xmm6, xmm6, 0x1
    vxorpd  xmm6, xmm6, xmm15           # i2

    vaddpd  xmm0, xmm3, xmm5
    vsubpd  xmm1, xmm3, xmm5
    vaddpd  xmm2, xmm4, xmm6
    vsubpd  xmm7, xmm4, xmm6
    vmulpd  xmm0, xmm0, xmm14
    vmulpd  xmm1, xmm1, xmm14
    vmulpd  xmm2, xmm2, xmm14
    vmulpd  xmm7, xmm7, xmm14
    vmovupd [r12 + 16], xmm0
    vmovupd [r12 + 32], xmm2
    vmovupd [r12 + 48], xmm7
    vmovupd [r12 + 64], xmm1

    add     rdi, 16
    add     rsi, 16
    add     rdx, 16
    add     rcx, 16
    add     r8, 16
    add     r12, 80
    dec     r10
    jnz     .Ls0_r5_k

# ---- End of Stage 0 -------------------------------------------------------
.Lstage0_done:
    cmp     QWORD PTR [rsp + 72], 1
    je      .Ldone

    # Swap src and dst: now [rsp + 56] holds Stage 0 output.
    mov     rax, [rsp + 56]
    mov     rdx, [rsp + 64]
    mov     [rsp + 56], rdx
    mov     [rsp + 64], rax
    mov     QWORD PTR [rsp + 88], 1     # s = 1

.Lstage_loop:
    mov     rax, [rsp + 88]             # s
    mov     rcx, [rsp + 72]             # stages
    cmp     rax, rcx
    jae     .Ldone

    # Set ymm15 = .Lconst_conj, ymm14 = [sr, si, sr, si].
    vmovapd ymm15, [rip + .Lconst_conj]
    lea     rdx, [rax + 1]
    cmp     rdx, rcx
    je      .Lstage_final_scale
    vmovapd ymm14, [rip + .Lconst_ones]
    jmp     .Lstage_scale_ok
.Lstage_final_scale:
    vbroadcastsd ymm14, QWORD PTR [rsp + 48]
    cmp     QWORD PTR [rsp + 40], 0
    je      .Lstage_scale_ok
    vxorpd  ymm14, ymm14, ymm15
.Lstage_scale_ok:

    movzx   ebp, BYTE PTR [rsp + 96 + rax]  # r = radices[s]
    mov     r8, [rsp + 80]              # m
    mov     r9, r8
    imul    r9, rbp                     # r * m
    mov     rax, [rsp + 32]             # n
    xor     edx, edx
    div     r9                          # q = n / (r * m)
    mov     [rsp + 120], rax            # q
    mov     r10, r8
    shl     r10, 4                      # m_bytes = m * 16
    mov     [rsp + 136], r10
    imul    rax, r10                    # q_m_bytes = q * m_bytes
    mov     [rsp + 128], rax

    cmp     ebp, 4
    je      .Lstage_r4
    cmp     ebp, 2
    je      .Lstage_r2
    cmp     ebp, 3
    je      .Lstage_r3
    jmp     .Lstage_r5

# ---- Stage radix 4 (m even >= 4) ------------------------------------------
.Lstage_r4:
    mov     r10, [rsp + 128]            # quarter_bytes
    mov     r11, [rsp + 136]            # m_bytes
    mov     rdi, [rsp + 56]             # pa = src
    mov     r12, [rsp + 64]             # d0 = dst
    mov     rcx, [rsp + 120]            # q_cnt
    # Wait: rcx is needed for pd, so keep q_cnt in [rsp + 120]!

.Lstage_r4_k:
    mov     r10, [rsp + 128]
    mov     r11, [rsp + 136]
    lea     rsi, [rdi + r10]
    lea     rdx, [rsi + r10]
    lea     rcx, [rdx + r10]
    lea     r13, [r12 + r11]
    lea     r14, [r13 + r11]
    lea     r15, [r14 + r11]
    mov     rax, [rsp + 8]              # w1
    lea     r8, [rax + r11]             # w2
    lea     r9, [r8 + r11]              # w3
    mov     rbx, [rsp + 80]             # m
    shr     rbx, 1                      # j_cnt = m / 2 >= 2

.p2align 4
.Lstage_r4_j:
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

    vaddpd  ymm1, ymm0, ymm7
    vsubpd  ymm2, ymm0, ymm7
    vaddpd  ymm3, ymm6, ymm8
    vsubpd  ymm4, ymm6, ymm8

    vaddpd  ymm0, ymm1, ymm3
    vsubpd  ymm1, ymm1, ymm3
    vpermilpd ymm4, ymm4, 0x5
    vxorpd  ymm4, ymm4, ymm15
    vaddpd  ymm5, ymm2, ymm4
    vsubpd  ymm6, ymm2, ymm4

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
    jnz     .Lstage_r4_j

    mov     r12, r15
    dec     QWORD PTR [rsp + 120]
    jnz     .Lstage_r4_k

    mov     r11, [rsp + 136]
    lea     r10, [r11 + r11 * 2]        # 3 * m_bytes
    add     [rsp + 8], r10
    jmp     .Lstage_next

# ---- Stage radix 2 (m even >= 4) ------------------------------------------
.Lstage_r2:
    mov     rdi, [rsp + 56]             # pa
    mov     r12, [rsp + 64]             # d0
.Lstage_r2_k:
    mov     r10, [rsp + 128]            # half_bytes
    mov     r11, [rsp + 136]            # m_bytes
    lea     rsi, [rdi + r10]
    lea     r13, [r12 + r11]
    mov     rax, [rsp + 8]              # w1
    mov     rbx, [rsp + 80]
    shr     rbx, 1                      # m / 2 >= 2

.p2align 4
.Lstage_r2_j:
    vmovupd ymm0, [rdi]
    vmovupd ymm1, [rsi]
    vmovupd ymm4, [rax]
    vmovddup ymm5, ymm4
    vpermilpd ymm4, ymm4, 0xF
    vpermilpd ymm6, ymm1, 0x5
    vmulpd  ymm6, ymm6, ymm4
    vfmaddsub231pd ymm6, ymm1, ymm5

    vaddpd  ymm2, ymm0, ymm6
    vsubpd  ymm3, ymm0, ymm6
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
    jnz     .Lstage_r2_j

    mov     r12, r13
    dec     QWORD PTR [rsp + 120]
    jnz     .Lstage_r2_k

    mov     r11, [rsp + 136]
    add     [rsp + 8], r11
    jmp     .Lstage_next

# ---- Stage radix 3 (m >= 2, even or odd) ----------------------------------
.Lstage_r3:
    vmovapd ymm13, [rip + .Lconst_neg_half]
    vmovapd ymm12, [rip + .Lconst_s3_sign]
    mov     rdi, [rsp + 56]             # pa
    mov     r12, [rsp + 64]             # d0

.Lstage_r3_k:
    mov     r10, [rsp + 128]            # q_m_bytes
    mov     r11, [rsp + 136]            # m_bytes
    lea     rsi, [rdi + r10]            # pb
    lea     rdx, [rsi + r10]            # pc
    lea     r13, [r12 + r11]            # d1
    lea     r14, [r13 + r11]            # d2
    mov     rax, [rsp + 8]              # w1
    lea     r8, [rax + r11]             # w2
    mov     rbx, [rsp + 80]             # m
    shr     rbx, 1                      # pairs = m / 2
    test    rbx, rbx
    jz      .Lstage_r3_tail

.p2align 4
.Lstage_r3_j:
    vmovupd ymm0, [rdi]                 # x0
    vmovupd ymm1, [rsi]                 # b0
    vmovupd ymm2, [rdx]                 # c0

    vmovupd ymm4, [rax]
    vmovddup ymm5, ymm4
    vpermilpd ymm4, ymm4, 0xF
    vpermilpd ymm6, ymm1, 0x5
    vmulpd  ymm6, ymm6, ymm4
    vfmaddsub231pd ymm6, ymm1, ymm5     # x1

    vmovupd ymm4, [r8]
    vmovddup ymm5, ymm4
    vpermilpd ymm4, ymm4, 0xF
    vpermilpd ymm7, ymm2, 0x5
    vmulpd  ymm7, ymm7, ymm4
    vfmaddsub231pd ymm7, ymm2, ymm5     # x2

    vaddpd  ymm1, ymm6, ymm7            # t1
    vsubpd  ymm2, ymm6, ymm7            # t2
    vaddpd  ymm3, ymm0, ymm1            # y0
    vmulpd  ymm3, ymm3, ymm14
    vmovupd [r12], ymm3

    vmovapd ymm4, ymm0
    vfmadd231pd ymm4, ymm1, ymm13       # m1 = x0 - 0.5*t1
    vpermilpd ymm2, ymm2, 0x5
    vmulpd  ymm2, ymm2, ymm12           # m2 = s3 * (-i * t2)
    vaddpd  ymm5, ymm4, ymm2            # y1
    vsubpd  ymm6, ymm4, ymm2            # y2
    vmulpd  ymm5, ymm5, ymm14
    vmulpd  ymm6, ymm6, ymm14
    vmovupd [r13], ymm5
    vmovupd [r14], ymm6

    add     rdi, 32
    add     rsi, 32
    add     rdx, 32
    add     r12, 32
    add     r13, 32
    add     r14, 32
    add     rax, 32
    add     r8, 32
    dec     rbx
    jnz     .Lstage_r3_j

.Lstage_r3_tail:
    test    QWORD PTR [rsp + 80], 1
    jz      .Lstage_r3_next_k
    vmovupd xmm0, [rdi]
    vmovupd xmm1, [rsi]
    vmovupd xmm2, [rdx]

    vmovupd xmm4, [rax]
    vmovddup xmm5, xmm4
    vpermilpd xmm4, xmm4, 0x3
    vpermilpd xmm6, xmm1, 0x1
    vmulpd  xmm6, xmm6, xmm4
    vfmaddsub231pd xmm6, xmm1, xmm5

    vmovupd xmm4, [r8]
    vmovddup xmm5, xmm4
    vpermilpd xmm4, xmm4, 0x3
    vpermilpd xmm7, xmm2, 0x1
    vmulpd  xmm7, xmm7, xmm4
    vfmaddsub231pd xmm7, xmm2, xmm5

    vaddpd  xmm1, xmm6, xmm7
    vsubpd  xmm2, xmm6, xmm7
    vaddpd  xmm3, xmm0, xmm1
    vmulpd  xmm3, xmm3, xmm14
    vmovupd [r12], xmm3

    vmovapd xmm4, xmm0
    vfmadd231pd xmm4, xmm1, xmm13
    vpermilpd xmm2, xmm2, 0x1
    vmulpd  xmm2, xmm2, xmm12
    vaddpd  xmm5, xmm4, xmm2
    vsubpd  xmm6, xmm4, xmm2
    vmulpd  xmm5, xmm5, xmm14
    vmulpd  xmm6, xmm6, xmm14
    vmovupd [r13], xmm5
    vmovupd [r14], xmm6

    add     rdi, 16
    add     r14, 16

.Lstage_r3_next_k:
    mov     r12, r14
    dec     QWORD PTR [rsp + 120]
    jnz     .Lstage_r3_k

    mov     r11, [rsp + 136]
    shl     r11, 1
    add     [rsp + 8], r11
    jmp     .Lstage_next

# ---- Stage radix 5 (m >= 2, even or odd) ----------------------------------
.Lstage_r5:
    mov     rdi, [rsp + 56]             # pa
    mov     r12, [rsp + 64]             # d0

.Lstage_r5_k:
    mov     r10, [rsp + 128]            # q_m_bytes
    mov     r11, [rsp + 136]            # m_bytes
    lea     rsi, [rdi + r10]            # pb
    lea     rdx, [rsi + r10]            # pc
    lea     rcx, [rdx + r10]            # pd
    lea     r8, [rcx + r10]             # pe

    mov     rbp, r12                    # d0
    lea     r9, [rbp + r11]             # d1
    lea     r10, [r9 + r11]             # d2
    lea     r12, [r10 + r11 * 2]        # d4 = d2 + 2*m_bytes
    mov     r13, [rsp + 8]              # w1
    lea     r14, [r13 + r11]            # w2
    lea     r15, [r14 + r11]            # w3
    lea     rax, [r15 + r11]            # w4
    lea     r11, [r10 + r11]            # d3 = d2 + m_bytes
    mov     rbx, [rsp + 80]             # m
    shr     rbx, 1                      # pairs = m / 2
    test    rbx, rbx
    jz      .Lstage_r5_tail

.p2align 4
.Lstage_r5_j:
    vmovupd ymm0, [rdi]                 # x0

    vmovupd ymm1, [rsi]
    vmovupd ymm4, [r13]
    vmovddup ymm5, ymm4
    vpermilpd ymm4, ymm4, 0xF
    vpermilpd ymm7, ymm1, 0x5
    vmulpd  ymm7, ymm7, ymm4
    vfmaddsub231pd ymm7, ymm1, ymm5     # x1

    vmovupd ymm1, [rdx]
    vmovupd ymm4, [r14]
    vmovddup ymm5, ymm4
    vpermilpd ymm4, ymm4, 0xF
    vpermilpd ymm8, ymm1, 0x5
    vmulpd  ymm8, ymm8, ymm4
    vfmaddsub231pd ymm8, ymm1, ymm5     # x2

    vmovupd ymm1, [rcx]
    vmovupd ymm4, [r15]
    vmovddup ymm5, ymm4
    vpermilpd ymm4, ymm4, 0xF
    vpermilpd ymm2, ymm1, 0x5
    vmulpd  ymm2, ymm2, ymm4
    vfmaddsub231pd ymm2, ymm1, ymm5     # x3 (temp in ymm2)

    vmovupd ymm1, [r8]
    vmovupd ymm4, [rax]
    vmovddup ymm5, ymm4
    vpermilpd ymm4, ymm4, 0xF
    vpermilpd ymm3, ymm1, 0x5
    vmulpd  ymm3, ymm3, ymm4
    vfmaddsub231pd ymm3, ymm1, ymm5     # x4 (temp in ymm3)

    vaddpd  ymm1, ymm7, ymm3            # t1 = x1 + x4
    vsubpd  ymm7, ymm7, ymm3            # t3 = x1 - x4
    vaddpd  ymm3, ymm8, ymm2            # t2 = x2 + x3
    vsubpd  ymm8, ymm8, ymm2            # t4 = x2 - x3

    vaddpd  ymm4, ymm1, ymm3
    vaddpd  ymm4, ymm0, ymm4            # y0
    vmulpd  ymm4, ymm4, ymm14
    vmovupd [rbp], ymm4

    vbroadcastsd ymm9, [rip + .Lconst_c51]
    vbroadcastsd ymm10, [rip + .Lconst_c52]
    vmovapd ymm4, ymm0
    vfmadd231pd ymm4, ymm1, ymm9
    vfmadd231pd ymm4, ymm3, ymm10       # r1
    vmovapd ymm5, ymm0
    vfmadd231pd ymm5, ymm1, ymm10
    vfmadd231pd ymm5, ymm3, ymm9        # r2

    vbroadcastsd ymm9, [rip + .Lconst_s51]
    vbroadcastsd ymm10, [rip + .Lconst_s52]
    vmulpd  ymm6, ymm7, ymm9
    vfmadd231pd ymm6, ymm8, ymm10
    vpermilpd ymm6, ymm6, 0x5
    vxorpd  ymm6, ymm6, ymm15           # i1

    vmulpd  ymm2, ymm8, ymm9
    vfmsub231pd ymm2, ymm7, ymm10       # s52*t3 - s51*t4
    vpermilpd ymm2, ymm2, 0x5
    vxorpd  ymm2, ymm2, ymm15           # i2

    vaddpd  ymm0, ymm4, ymm6            # y1
    vsubpd  ymm1, ymm4, ymm6            # y4
    vaddpd  ymm3, ymm5, ymm2            # y2
    vsubpd  ymm4, ymm5, ymm2            # y3
    vmulpd  ymm0, ymm0, ymm14
    vmulpd  ymm1, ymm1, ymm14
    vmulpd  ymm3, ymm3, ymm14
    vmulpd  ymm4, ymm4, ymm14
    vmovupd [r9], ymm0
    vmovupd [r10], ymm3
    vmovupd [r11], ymm4
    vmovupd [r12], ymm1

    add     rdi, 32
    add     rsi, 32
    add     rdx, 32
    add     rcx, 32
    add     r8, 32
    add     rbp, 32
    add     r9, 32
    add     r10, 32
    add     r11, 32
    add     r12, 32
    add     r13, 32
    add     r14, 32
    add     r15, 32
    add     rax, 32
    dec     rbx
    jnz     .Lstage_r5_j

.Lstage_r5_tail:
    test    QWORD PTR [rsp + 80], 1
    jz      .Lstage_r5_next_k
    vmovupd xmm0, [rdi]

    vmovupd xmm1, [rsi]
    vmovupd xmm4, [r13]
    vmovddup xmm5, xmm4
    vpermilpd xmm4, xmm4, 0x3
    vpermilpd xmm7, xmm1, 0x1
    vmulpd  xmm7, xmm7, xmm4
    vfmaddsub231pd xmm7, xmm1, xmm5

    vmovupd xmm1, [rdx]
    vmovupd xmm4, [r14]
    vmovddup xmm5, xmm4
    vpermilpd xmm4, xmm4, 0x3
    vpermilpd xmm8, xmm1, 0x1
    vmulpd  xmm8, xmm8, xmm4
    vfmaddsub231pd xmm8, xmm1, xmm5

    vmovupd xmm1, [rcx]
    vmovupd xmm4, [r15]
    vmovddup xmm5, xmm4
    vpermilpd xmm4, xmm4, 0x3
    vpermilpd xmm2, xmm1, 0x1
    vmulpd  xmm2, xmm2, xmm4
    vfmaddsub231pd xmm2, xmm1, xmm5

    vmovupd xmm1, [r8]
    vmovupd xmm4, [rax]
    vmovddup xmm5, xmm4
    vpermilpd xmm4, xmm4, 0x3
    vpermilpd xmm3, xmm1, 0x1
    vmulpd  xmm3, xmm3, xmm4
    vfmaddsub231pd xmm3, xmm1, xmm5

    vaddpd  xmm1, xmm7, xmm3
    vsubpd  xmm7, xmm7, xmm3
    vaddpd  xmm3, xmm8, xmm2
    vsubpd  xmm8, xmm8, xmm2

    vaddpd  xmm4, xmm1, xmm3
    vaddpd  xmm4, xmm0, xmm4
    vmulpd  xmm4, xmm4, xmm14
    vmovupd [rbp], xmm4

    vmovddup xmm9, [rip + .Lconst_c51]
    vmovddup xmm10, [rip + .Lconst_c52]
    vmovapd xmm4, xmm0
    vfmadd231pd xmm4, xmm1, xmm9
    vfmadd231pd xmm4, xmm3, xmm10
    vmovapd xmm5, xmm0
    vfmadd231pd xmm5, xmm1, xmm10
    vfmadd231pd xmm5, xmm3, xmm9

    vmovddup xmm9, [rip + .Lconst_s51]
    vmovddup xmm10, [rip + .Lconst_s52]
    vmulpd  xmm6, xmm7, xmm9
    vfmadd231pd xmm6, xmm8, xmm10
    vpermilpd xmm6, xmm6, 0x1
    vxorpd  xmm6, xmm6, xmm15

    vmulpd  xmm2, xmm8, xmm9
    vfmsub231pd xmm2, xmm7, xmm10
    vpermilpd xmm2, xmm2, 0x1
    vxorpd  xmm2, xmm2, xmm15

    vaddpd  xmm0, xmm4, xmm6
    vsubpd  xmm1, xmm4, xmm6
    vaddpd  xmm3, xmm5, xmm2
    vsubpd  xmm4, xmm5, xmm2
    vmulpd  xmm0, xmm0, xmm14
    vmulpd  xmm1, xmm1, xmm14
    vmulpd  xmm3, xmm3, xmm14
    vmulpd  xmm4, xmm4, xmm14
    vmovupd [r9], xmm0
    vmovupd [r10], xmm3
    vmovupd [r11], xmm4
    vmovupd [r12], xmm1

    add     rdi, 16
    add     r12, 16

.Lstage_r5_next_k:
    dec     QWORD PTR [rsp + 120]
    jnz     .Lstage_r5_k

    mov     r11, [rsp + 136]
    shl     r11, 2
    add     [rsp + 8], r11

.Lstage_next:
    mov     rax, [rsp + 88]
    movzx   ebp, BYTE PTR [rsp + 96 + rax]
    mov     rcx, [rsp + 80]
    imul    rcx, rbp
    mov     [rsp + 80], rcx
    inc     rax
    mov     [rsp + 88], rax
    mov     rcx, [rsp + 56]
    mov     rdx, [rsp + 64]
    mov     [rsp + 56], rdx
    mov     [rsp + 64], rcx
    jmp     .Lstage_loop

.Ldone:
    xor     eax, eax
    jmp     .Lepilogue

.Ldecline:
    mov     rax, -1

.Lepilogue:
    vzeroupper
    add     rsp, 152
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

.size fft_smooth_inexact_c128, .-fft_smooth_inexact_c128
.section .note.GNU-stack,"",@progbits
