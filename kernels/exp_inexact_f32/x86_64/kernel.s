.intel_syntax noprefix
# void exp_inexact_f32(const float *x, float *out, size_t n);
#
# rdi = x, rsi = out, rdx = n. out[i] = exp(x[i]) within 1 ULP of exact
# (<= 3 ULP vs NumPy on x86-64).
#
# Clean-room IEEE-754 single-precision exp with no lookup table and no
# dependency on any C library.
#   Fast path (|x| <= 87.0f):
#     k_magic = fma(x, INV_LN2, MAGIC_BIAS)   (MAGIC_BIAS = 1.5*2^23 + 127)
#     k = k_magic - MAGIC_BIAS
#     scale = bits(k_magic) << 23             (exact 2^k)
#     r = (x - k*LN2_HI) - k*LN2_LO           (|r| <= ln(2)/2)
#     exp(r) = 1 + r + r^2 * (P_even(r^2) + r * P_odd(r^2))  (degree 6)
#     out = exp(r) * scale
#   Main loop processes 16 elements (two 8-lane AVX2 vectors) per iteration,
#   loading both inputs before storing outputs so out may alias x safely and
#   close-placement store-forwarding stalls are avoided.

.text
.globl exp_inexact_f32
.type exp_inexact_f32, @function
.p2align 4
exp_inexact_f32:
    vbroadcastss ymm15, [rip + .Labs_mask]
    vbroadcastss ymm14, [rip + .Lfast_max]
    vbroadcastss ymm13, [rip + .Linv_ln2]
    vbroadcastss ymm12, [rip + .Lmagic_bias]
    vbroadcastss ymm11, [rip + .Lln2_hi]
    vbroadcastss ymm10, [rip + .Lln2_lo]
    vbroadcastss ymm9,  [rip + .Lone]

    cmp     rdx, 16
    jb      .Lvec8

.p2align 4
.Lvec16:
    vmovups ymm0, [rdi]                 # xA
    vmovups ymm1, [rdi + 32]            # xB

    vandps  ymm2, ymm0, ymm15           # |xA|
    vandps  ymm3, ymm1, ymm15           # |xB|
    vpcmpgtd ymm4, ymm2, ymm14          # |xA| > 87.0f (bit 31 is 0 -> unsigned >)
    vpcmpgtd ymm5, ymm3, ymm14          # |xB| > 87.0f
    vpor    ymm4, ymm4, ymm5
    vptest  ymm4, ymm4
    jnz     .Lvec16_patch

    vmovaps ymm2, ymm12
    vmovaps ymm3, ymm12
    vfmadd231ps ymm2, ymm0, ymm13       # kmA
    vfmadd231ps ymm3, ymm1, ymm13       # kmB
    vsubps  ymm4, ymm2, ymm12           # kA
    vsubps  ymm5, ymm3, ymm12           # kB
    vpslld  ymm2, ymm2, 23              # scaleA = 2^kA
    vpslld  ymm3, ymm3, 23              # scaleB = 2^kB

    vfnmadd231ps ymm0, ymm4, ymm11      # xA - kA*LN2_HI
    vfnmadd231ps ymm1, ymm5, ymm11      # xB - kB*LN2_HI
    vfnmadd231ps ymm0, ymm4, ymm10      # rA
    vfnmadd231ps ymm1, ymm5, ymm10      # rB

    vmulps  ymm4, ymm0, ymm0            # r2A
    vmulps  ymm5, ymm1, ymm1            # r2B

    # 2-way Horner degree 6: even = c2 + r2*(c4 + c6*r2), odd = c3 + c5*r2.
    vbroadcastss ymm6, [rip + .Lc6]
    vbroadcastss ymm8, [rip + .Lc5]
    vmovaps ymm7, ymm6
    vmulps  ymm6, ymm6, ymm4            # c6*r2A
    vmulps  ymm7, ymm7, ymm5            # c6*r2B
    vaddps  ymm6, ymm6, [rip + .Lc4_v]  # c4 + c6*r2A
    vaddps  ymm7, ymm7, [rip + .Lc4_v]  # c4 + c6*r2B

    vfmadd213ps ymm6, ymm4, [rip + .Lc2_v] # eA
    vfmadd213ps ymm7, ymm5, [rip + .Lc2_v] # eB

    vmovaps ymm15, ymm8
    vfmadd213ps ymm8, ymm4, [rip + .Lc3_v] # oA
    vfmadd213ps ymm15, ymm5, [rip + .Lc3_v] # oB

    vfmadd231ps ymm6, ymm8, ymm0        # pA = eA + rA*oA
    vfmadd231ps ymm7, ymm15, ymm1       # pB = eB + rB*oB

    vfmadd231ps ymm0, ymm4, ymm6        # rA + r2A*pA
    vfmadd231ps ymm1, ymm5, ymm7        # rB + r2B*pB
    vaddps  ymm0, ymm0, ymm9            # 1 + rA + r2A*pA
    vaddps  ymm1, ymm1, ymm9            # 1 + rB + r2B*pB
    vmulps  ymm0, ymm0, ymm2            # outA
    vmulps  ymm1, ymm1, ymm3            # outB

    vbroadcastss ymm15, [rip + .Labs_mask]
    vmovups [rsi], ymm0
    vmovups [rsi + 32], ymm1
    add     rdi, 64
    add     rsi, 64
    sub     rdx, 16
    cmp     rdx, 16
    jae     .Lvec16

.Lvec8:
    cmp     rdx, 8
    jb      .Ltail

    vmovups ymm0, [rdi]
    vandps  ymm2, ymm0, ymm15
    vpcmpgtd ymm4, ymm2, ymm14
    vptest  ymm4, ymm4
    jnz     .Ltail

    vmovaps ymm2, ymm12
    vfmadd231ps ymm2, ymm0, ymm13
    vsubps  ymm4, ymm2, ymm12
    vpslld  ymm2, ymm2, 23
    vfnmadd231ps ymm0, ymm4, ymm11
    vfnmadd231ps ymm0, ymm4, ymm10
    vmulps  ymm4, ymm0, ymm0
    vbroadcastss ymm6, [rip + .Lc6]
    vbroadcastss ymm8, [rip + .Lc5]
    vfmadd213ps ymm6, ymm4, [rip + .Lc4_v]
    vfmadd213ps ymm6, ymm4, [rip + .Lc2_v]
    vfmadd213ps ymm8, ymm4, [rip + .Lc3_v]
    vfmadd231ps ymm6, ymm8, ymm0
    vfmadd231ps ymm0, ymm4, ymm6
    vaddps  ymm0, ymm0, ymm9
    vmulps  ymm0, ymm0, ymm2
    vmovups [rsi], ymm0
    add     rdi, 32
    add     rsi, 32
    sub     rdx, 8

.Ltail:
    test    rdx, rdx
    jz      .Ldone
.Ltail_loop:
    vmovss  xmm0, [rdi]
    lea     r10, [rip + .Ltail_ret]
    jmp     .Lscalar
.Ltail_ret:
    vmovss  [rsi], xmm0
    add     rdi, 4
    add     rsi, 4
    dec     rdx
    jnz     .Ltail_loop

.Ldone:
    vzeroupper
    ret

.Lvec16_patch:
    # Save original inputs in SysV red zone (safe even when out == x).
    vmovups [rsp - 64], ymm0
    vmovups [rsp - 32], ymm1

    # Recompute per-lane special masks (|x| > 87.0f, incl. inf and NaN).
    vpcmpgtd ymm4, ymm2, ymm14          # specA
    vpcmpgtd ymm5, ymm3, ymm14          # specB
    vmovmskps eax, ymm4
    vmovmskps ecx, ymm5
    shl     ecx, 8
    or      eax, ecx
    mov     [rsp - 68], eax             # save spec_mask

    # Sanitize special lanes to +0.0f so the vector fast path raises no flags.
    vandnps ymm0, ymm4, ymm0
    vandnps ymm1, ymm5, ymm1

    vmovaps ymm2, ymm12
    vmovaps ymm3, ymm12
    vfmadd231ps ymm2, ymm0, ymm13
    vfmadd231ps ymm3, ymm1, ymm13
    vsubps  ymm4, ymm2, ymm12
    vsubps  ymm5, ymm3, ymm12
    vpslld  ymm2, ymm2, 23
    vpslld  ymm3, ymm3, 23
    vfnmadd231ps ymm0, ymm4, ymm11
    vfnmadd231ps ymm1, ymm5, ymm11
    vfnmadd231ps ymm0, ymm4, ymm10
    vfnmadd231ps ymm1, ymm5, ymm10
    vmulps  ymm4, ymm0, ymm0
    vmulps  ymm5, ymm1, ymm1
    vbroadcastss ymm6, [rip + .Lc6]
    vbroadcastss ymm8, [rip + .Lc5]
    vmovaps ymm7, ymm6
    vmulps  ymm6, ymm6, ymm4
    vmulps  ymm7, ymm7, ymm5
    vaddps  ymm6, ymm6, [rip + .Lc4_v]
    vaddps  ymm7, ymm7, [rip + .Lc4_v]
    vfmadd213ps ymm6, ymm4, [rip + .Lc2_v]
    vfmadd213ps ymm7, ymm5, [rip + .Lc2_v]
    vmovaps ymm15, ymm8
    vfmadd213ps ymm8, ymm4, [rip + .Lc3_v]
    vfmadd213ps ymm15, ymm5, [rip + .Lc3_v]
    vfmadd231ps ymm6, ymm8, ymm0
    vfmadd231ps ymm7, ymm15, ymm1
    vfmadd231ps ymm0, ymm4, ymm6
    vfmadd231ps ymm1, ymm5, ymm7
    vaddps  ymm0, ymm0, ymm9
    vaddps  ymm1, ymm1, ymm9
    vmulps  ymm0, ymm0, ymm2
    vmulps  ymm1, ymm1, ymm3
    vbroadcastss ymm15, [rip + .Labs_mask]

    vmovups ymm2, [rsp - 64]            # orig xA
    vmovups ymm3, [rsp - 32]            # orig xB
    mov     r8d, [rsp - 68]             # remaining spec_mask

    # Handle finite pure underflow (0xc2d00001 <= bits <= 0xff7fffff) in SIMD.
    vbroadcastss ymm8, [rip + .Luf_lo_p1]
    vpsubd  ymm4, ymm2, ymm8
    vpsubd  ymm5, ymm3, ymm8
    vbroadcastss ymm8, [rip + .Luf_span_m1]
    vpminud ymm6, ymm4, ymm8
    vpminud ymm7, ymm5, ymm8
    vpcmpeqd ymm6, ymm6, ymm4           # ufA
    vpcmpeqd ymm7, ymm7, ymm5           # ufB
    vmovmskps eax, ymm6
    vmovmskps ecx, ymm7
    shl     ecx, 8
    or      eax, ecx
    test    eax, eax
    jz      .Lvec16_p_no_uf
    vandnps ymm0, ymm6, ymm0            # -> +0.0f
    vandnps ymm1, ymm7, ymm1
    not     eax
    and     r8d, eax
    vstmxcsr [rsp - 80]                 # avoid repeated underflow microcode assists
    test    byte ptr [rsp - 80], 0x10   # MXCSR.UE (bit 4) already set?
    jnz     .Lvec16_p_no_uf
    vmovss  xmm8, [rip + .Lflt_min]
    vmulss  xmm8, xmm8, xmm8            # raise FE_UNDERFLOW once
.Lvec16_p_no_uf:

    # Handle NaNs (|x| > 0x7f800000) in SIMD via masked x + x (quiets sNaN + FE_INVALID).
    vbroadcastss ymm8, [rip + .Linf_bits]
    vandps  ymm4, ymm2, ymm15
    vandps  ymm5, ymm3, ymm15
    vpcmpgtd ymm6, ymm4, ymm8           # nanA
    vpcmpgtd ymm7, ymm5, ymm8           # nanB
    vmovmskps eax, ymm6
    vmovmskps ecx, ymm7
    shl     ecx, 8
    or      eax, ecx
    test    eax, eax
    jz      .Lvec16_p_no_nan
    vandps  ymm4, ymm2, ymm6
    vandps  ymm5, ymm3, ymm7
    vaddps  ymm4, ymm4, ymm4
    vaddps  ymm5, ymm5, ymm5
    vblendvps ymm0, ymm0, ymm4, ymm6
    vblendvps ymm1, ymm1, ymm5, ymm7
    not     eax
    and     r8d, eax
.Lvec16_p_no_nan:

    vmovups [rsi], ymm0
    vmovups [rsi + 32], ymm1

    # Patch only remaining special lanes (±inf, transition bands, overflow).
    test    r8d, r8d
    jz      .Lvec16_p_done
    mov     ecx, r8d
.Lvec16_p_loop:
    bsf     r9d, ecx
    lea     r8d, [rcx - 1]
    and     ecx, r8d
    vmovss  xmm0, [rsp - 64 + r9*4]
    mov     [rsp - 80], r9
    lea     r10, [rip + .Lvec16_p_ret]
    jmp     .Lscalar
.Lvec16_p_ret:
    mov     r9, [rsp - 80]
    vmovss  [rsi + r9*4], xmm0
    test    ecx, ecx
    jnz     .Lvec16_p_loop

.Lvec16_p_done:
    add     rdi, 64
    add     rsi, 64
    sub     rdx, 16
    cmp     rdx, 16
    jae     .Lvec16
    jmp     .Lvec8

# ---------------------------------------------------------------------------
# Scalar fallback: xmm0 = x -> xmm0 = exp(x), returns via jmp r10.
# Preserves rdi, rsi, rdx, rcx, ymm9..ymm15.
# ---------------------------------------------------------------------------
.Lscalar:
    vmovd   eax, xmm0
    mov     r8d, eax
    and     r8d, 0x7fffffff
    cmp     r8d, 0x7f800000
    jae     .Lsc_inf_nan
    cmp     r8d, 0x42ae0000             # 87.0f
    ja      .Lsc_edge

    # Fast scalar path (|x| <= 87.0f).
    vmovaps xmm1, xmm12
    vfmadd231ss xmm1, xmm0, xmm13       # k_magic
    vsubss  xmm2, xmm1, xmm12           # k
    vmovd   r9d, xmm1
    shl     r9d, 23
    vmovd   xmm1, r9d                   # scale
    vfnmadd231ss xmm0, xmm2, xmm11      # x - k*LN2_HI
    vfnmadd231ss xmm0, xmm2, xmm10      # r
    vmulss  xmm2, xmm0, xmm0            # r2
    vmovss  xmm3, [rip + .Lc6]
    vmovss  xmm4, [rip + .Lc5]
    vfmadd213ss xmm3, xmm2, [rip + .Lc4]
    vfmadd213ss xmm3, xmm2, [rip + .Lc2]
    vfmadd213ss xmm4, xmm2, [rip + .Lc3]
    vfmadd231ss xmm3, xmm4, xmm0
    vfmadd231ss xmm0, xmm2, xmm3
    vaddss  xmm0, xmm0, xmm9
    vmulss  xmm0, xmm0, xmm1
    jmp     r10

.Lsc_inf_nan:
    jne     .Lsc_nan
    test    eax, eax
    jns     .Lsc_ret                    # +inf -> +inf
    vxorps  xmm0, xmm0, xmm0            # -inf -> +0.0f
.Lsc_ret:
    jmp     r10
.Lsc_nan:
    vaddss  xmm0, xmm0, xmm0            # quiet sNaN + FE_INVALID
    jmp     r10

.Lsc_edge:
    test    eax, eax
    js      .Lsc_neg_edge
    cmp     r8d, 0x42b17217
    ja      .Lsc_overflow
    jmp     .Lsc_f64_exp
.Lsc_neg_edge:
    cmp     r8d, 0x42d00000             # 104.0f
    ja      .Lsc_underflow
    jmp     .Lsc_f64_exp

.Lsc_overflow:
    vmovss  xmm0, [rip + .Lflt_max]
    vmulss  xmm0, xmm0, xmm0
    jmp     r10

.Lsc_underflow:
    vmovss  xmm0, [rip + .Lflt_min]
    vmulss  xmm0, xmm0, xmm0
    jmp     r10

.Lsc_f64_exp:
    vcvtss2sd xmm0, xmm0, xmm0
    vmovsd  xmm1, [rip + .Lmagic_bias_d]
    vfmadd231sd xmm1, xmm0, [rip + .Linv_ln2_d]
    vsubsd  xmm2, xmm1, [rip + .Lmagic_bias_d]
    vmovq   rax, xmm1
    shl     rax, 52
    vmovq   xmm1, rax                   # scale = 2^k (always normal in double)
    vfnmadd231sd xmm0, xmm2, [rip + .Lln2_hi_d]
    vfnmadd231sd xmm0, xmm2, [rip + .Lln2_lo_d]
    vmovsd  xmm3, [rip + .Ldc8]
    vfmadd213sd xmm3, xmm0, [rip + .Ldc7]
    vfmadd213sd xmm3, xmm0, [rip + .Ldc6]
    vfmadd213sd xmm3, xmm0, [rip + .Ldc5]
    vfmadd213sd xmm3, xmm0, [rip + .Ldc4]
    vfmadd213sd xmm3, xmm0, [rip + .Ldc3]
    vfmadd213sd xmm3, xmm0, [rip + .Ldc2]
    vmulsd  xmm2, xmm0, xmm0
    vfmadd231sd xmm0, xmm3, xmm2
    vaddsd  xmm0, xmm0, [rip + .Lone_d]
    vmulsd  xmm0, xmm0, xmm1
    vcvtsd2ss xmm0, xmm0, xmm0
    jmp     r10

.section .rodata
.p2align 5
.Lc2_v:
    .long 0x3f000000, 0x3f000000, 0x3f000000, 0x3f000000
    .long 0x3f000000, 0x3f000000, 0x3f000000, 0x3f000000
.Lc3_v:
    .long 0x3e2aaa47, 0x3e2aaa47, 0x3e2aaa47, 0x3e2aaa47
    .long 0x3e2aaa47, 0x3e2aaa47, 0x3e2aaa47, 0x3e2aaa47
.Lc4_v:
    .long 0x3d2aaa2f, 0x3d2aaa2f, 0x3d2aaa2f, 0x3d2aaa2f
    .long 0x3d2aaa2f, 0x3d2aaa2f, 0x3d2aaa2f, 0x3d2aaa2f
.p2align 2
.Labs_mask:   .long 0x7fffffff
.Lfast_max:   .long 0x42ae0000
.Linv_ln2:    .long 0x3fb8aa3b
.Lmagic_bias: .long 0x4b40007f
.Lln2_hi:     .long 0x3f317200
.Lln2_lo:     .long 0x35bfbe8e
.Lone:        .long 0x3f800000
.Lc2:         .long 0x3f000000
.Lc3:         .long 0x3e2aaa47
.Lc4:         .long 0x3d2aaa2f
.Lc5:         .long 0x3c091da6
.Lc6:         .long 0x3ab6d9f2
.Lflt_max:    .long 0x7f7fffff
.Lflt_min:    .long 0x00800000
.Luf_lo_p1:   .long 0xc2d00001
.Luf_span_m1: .long 0x3caffffe
.Linf_bits:   .long 0x7f800000
.p2align 3
.Linv_ln2_d:    .quad 0x3ff71547652b82fe
.Lmagic_bias_d: .quad 0x43380000000003ff
.Lln2_hi_d:     .quad 0x3fe62e42fefa39ef
.Lln2_lo_d:     .quad 0x3c7abc9e3b39803f
.Lone_d:        .quad 0x3ff0000000000000
.Ldc8:          .quad 0x3efa01a01a01a01a
.Ldc7:          .quad 0x3f2a01a01a01a01a
.Ldc6:          .quad 0x3f56c16c16c16c17
.Ldc5:          .quad 0x3f81111111111111
.Ldc4:          .quad 0x3fa5555555555555
.Ldc3:          .quad 0x3fc5555555555555
.Ldc2:          .quad 0x3fe0000000000000

.section .note.GNU-stack,"",@progbits
