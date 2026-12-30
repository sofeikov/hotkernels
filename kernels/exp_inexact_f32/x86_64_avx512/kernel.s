.intel_syntax noprefix
# void exp_inexact_f32(const float *x, float *out, size_t n);
#
# rdi = x, rsi = out, rdx = n. out[i] = exp(x[i]) within 1 ULP of exact
# (<= 5 ULP vs NumPy AVX-512 SVML _la).
#
# Clean-room AVX-512 (x86-64-v4) IEEE-754 single-precision exp with no lookup
# table and no dependency on any C library.
#   Fast path (|x| <= 87.0f):
#     k_magic = fma(x, INV_LN2, MAGIC_BIAS)   (MAGIC_BIAS = 1.5*2^23 + 127)
#     k = k_magic - MAGIC_BIAS
#     scale = bits(k_magic) << 23             (exact 2^k)
#     r = (x - k*LN2_HI) - k*LN2_LO           (|r| <= ln(2)/2)
#     exp(r) = 1 + r + r^2 * (P_even(r^2) + r * P_odd(r^2))  (degree 6)
#     out = exp(r) * scale
#
# Main loop processes 32 elements (two 16-lane ZMM vectors) per iteration,
# holding all constants in zmm16..zmm27 and loading both inputs before storing
# so out may alias x safely.

.text
.globl exp_inexact_f32
.type exp_inexact_f32, @function
.p2align 6
exp_inexact_f32:
    vbroadcastss zmm16, [rip + .Labs_mask]
    vbroadcastss zmm17, [rip + .Lfast_max]
    vbroadcastss zmm18, [rip + .Linv_ln2]
    vbroadcastss zmm19, [rip + .Lmagic_bias]
    vbroadcastss zmm20, [rip + .Lln2_hi]
    vbroadcastss zmm21, [rip + .Lln2_lo]
    vbroadcastss zmm22, [rip + .Lone]
    vbroadcastss zmm23, [rip + .Lc2]
    vbroadcastss zmm24, [rip + .Lc3]
    vbroadcastss zmm25, [rip + .Lc4]
    vbroadcastss zmm26, [rip + .Lc5]
    vbroadcastss zmm27, [rip + .Lc6]
    xor     r11d, r11d                  # sticky deferred flags: bit0=FE_UNDERFLOW

    cmp     rdx, 32
    jb      .Lvec16

.p2align 6
.Lvec32:
    vmovups zmm0, [rdi]                 # xA
    vmovups zmm1, [rdi + 64]            # xB

    vpandd  zmm2, zmm0, zmm16           # |xA|
    vpandd  zmm3, zmm1, zmm16           # |xB|
    vpcmpud k1, zmm2, zmm17, 6          # |xA| > 87.0f (NaN > finite)
    vpcmpud k2, zmm3, zmm17, 6          # |xB| > 87.0f
    kortestw k1, k2
    jnz     .Lvec32_patch

    vmovaps zmm2, zmm19
    vmovaps zmm3, zmm19
    vfmadd231ps zmm2, zmm0, zmm18       # kmA
    vfmadd231ps zmm3, zmm1, zmm18       # kmB
    vsubps  zmm4, zmm2, zmm19           # kA
    vsubps  zmm5, zmm3, zmm19           # kB
    vpslld  zmm2, zmm2, 23              # scaleA = 2^kA
    vpslld  zmm3, zmm3, 23              # scaleB = 2^kB

    vfnmadd231ps zmm0, zmm4, zmm20      # xA - kA*LN2_HI
    vfnmadd231ps zmm1, zmm5, zmm20      # xB - kB*LN2_HI
    vfnmadd231ps zmm0, zmm4, zmm21      # rA
    vfnmadd231ps zmm1, zmm5, zmm21      # rB

    vmulps  zmm4, zmm0, zmm0            # r2A
    vmulps  zmm5, zmm1, zmm1            # r2B

    # 2-way Horner degree 6: even = c2 + r2*(c4 + c6*r2), odd = c3 + c5*r2.
    vmovaps zmm6, zmm27
    vmovaps zmm7, zmm27
    vmovaps zmm8, zmm26
    vmovaps zmm9, zmm26
    vfmadd213ps zmm6, zmm4, zmm25       # c4 + c6*r2A
    vfmadd213ps zmm7, zmm5, zmm25       # c4 + c6*r2B
    vfmadd213ps zmm8, zmm4, zmm24       # oA = c3 + c5*r2A
    vfmadd213ps zmm9, zmm5, zmm24       # oB = c3 + c5*r2B
    vfmadd213ps zmm6, zmm4, zmm23       # eA = c2 + r2A*(...)
    vfmadd213ps zmm7, zmm5, zmm23       # eB = c2 + r2B*(...)

    vfmadd231ps zmm6, zmm8, zmm0        # pA = eA + rA*oA
    vfmadd231ps zmm7, zmm9, zmm1        # pB = eB + rB*oB

    vfmadd231ps zmm0, zmm4, zmm6        # rA + r2A*pA
    vfmadd231ps zmm1, zmm5, zmm7        # rB + r2B*pB
    vaddps  zmm0, zmm0, zmm22           # 1 + rA + r2A*pA
    vaddps  zmm1, zmm1, zmm22           # 1 + rB + r2B*pB
    vmulps  zmm0, zmm0, zmm2            # outA
    vmulps  zmm1, zmm1, zmm3            # outB

    vmovups [rsi], zmm0
    vmovups [rsi + 64], zmm1
    add     rdi, 128
    add     rsi, 128
    sub     rdx, 32
    cmp     rdx, 32
    jae     .Lvec32
    jmp     .Lvec16

.Lvec32_patch:
    # Save original inputs in free regs zmm28..zmm29 (safe even when out == x).
    vmovaps zmm28, zmm0
    vmovaps zmm29, zmm1

    # Sanitize special lanes (k1, k2) to +0.0f so the vector fast path raises no flags.
    knotw   k5, k1
    knotw   k6, k2
    vmovaps zmm0{k5}{z}, zmm0
    vmovaps zmm1{k6}{z}, zmm1

    vmovaps zmm2, zmm19
    vmovaps zmm3, zmm19
    vfmadd231ps zmm2, zmm0, zmm18
    vfmadd231ps zmm3, zmm1, zmm18
    vsubps  zmm4, zmm2, zmm19
    vsubps  zmm5, zmm3, zmm19
    vpslld  zmm2, zmm2, 23
    vpslld  zmm3, zmm3, 23
    vfnmadd231ps zmm0, zmm4, zmm20
    vfnmadd231ps zmm1, zmm5, zmm20
    vfnmadd231ps zmm0, zmm4, zmm21
    vfnmadd231ps zmm1, zmm5, zmm21
    vmulps  zmm4, zmm0, zmm0
    vmulps  zmm5, zmm1, zmm1
    vmovaps zmm6, zmm27
    vmovaps zmm7, zmm27
    vmovaps zmm8, zmm26
    vmovaps zmm9, zmm26
    vfmadd213ps zmm6, zmm4, zmm25
    vfmadd213ps zmm7, zmm5, zmm25
    vfmadd213ps zmm8, zmm4, zmm24
    vfmadd213ps zmm9, zmm5, zmm24
    vfmadd213ps zmm6, zmm4, zmm23
    vfmadd213ps zmm7, zmm5, zmm23
    vfmadd231ps zmm6, zmm8, zmm0
    vfmadd231ps zmm7, zmm9, zmm1
    vfmadd231ps zmm0, zmm4, zmm6
    vfmadd231ps zmm1, zmm5, zmm7
    vaddps  zmm0, zmm0, zmm22
    vaddps  zmm1, zmm1, zmm22
    vmulps  zmm0, zmm0, zmm2
    vmulps  zmm1, zmm1, zmm3

    # Handle finite pure underflow (0xc2d00001 <= bits <= 0xff7fffff) in SIMD.
    vbroadcastss zmm30, [rip + .Luf_lo_p1]
    vbroadcastss zmm31, [rip + .Luf_span_m1]
    vpsubd  zmm2, zmm28, zmm30
    vpsubd  zmm3, zmm29, zmm30
    vpcmpud k3, zmm2, zmm31, 2          # ufA: <=u 0x3caffffe
    vpcmpud k4, zmm3, zmm31, 2          # ufB
    kortestw k3, k4
    jz      .Lvec32_p_no_uf
    or      r11d, 1                     # defer FE_UNDERFLOW
    knotw   k5, k3
    knotw   k6, k4
    vmovaps zmm0{k5}{z}, zmm0           # -> +0.0f
    vmovaps zmm1{k6}{z}, zmm1
    kandnw  k1, k3, k1
    kandnw  k2, k4, k2
.Lvec32_p_no_uf:

    # Handle NaNs (|x| > 0x7f800000) in SIMD via masked x + x (quiets sNaN + FE_INVALID).
    vpandd  zmm2, zmm28, zmm16
    vpandd  zmm3, zmm29, zmm16
    vbroadcastss zmm30, [rip + .Linf_bits]
    vpcmpud k3, zmm2, zmm30, 6          # nanA: >u 0x7f800000
    vpcmpud k4, zmm3, zmm30, 6          # nanB
    kortestw k3, k4
    jz      .Lvec32_p_no_nan
    vaddps  zmm0{k3}, zmm28, zmm28
    vaddps  zmm1{k4}, zmm29, zmm29
    kandnw  k1, k3, k1
    kandnw  k2, k4, k2
.Lvec32_p_no_nan:

    vmovups [rsi], zmm0
    vmovups [rsi + 64], zmm1

    # Patch only remaining special lanes (±inf, transition bands, overflow).
    kortestw k1, k2
    jz      .Lvec32_p_done
    kmovw   ecx, k1
    kmovw   r8d, k2
    shl     r8d, 16
    or      ecx, r8d
    sub     rsp, 136
    vmovups [rsp], zmm28
    vmovups [rsp + 64], zmm29
.Lvec32_p_loop:
    bsf     r9d, ecx
    lea     r8d, [rcx - 1]
    and     ecx, r8d
    vmovss  xmm0, [rsp + r9*4]
    mov     [rsp + 128], r9
    lea     r10, [rip + .Lvec32_p_ret]
    jmp     .Lscalar
.Lvec32_p_ret:
    mov     r9, [rsp + 128]
    vmovss  [rsi + r9*4], xmm0
    test    ecx, ecx
    jnz     .Lvec32_p_loop
    add     rsp, 136

.Lvec32_p_done:
    add     rdi, 128
    add     rsi, 128
    sub     rdx, 32
    cmp     rdx, 32
    jae     .Lvec32

.Lvec16:
    cmp     rdx, 16
    jb      .Ltail

    vmovups zmm0, [rdi]
    vpandd  zmm2, zmm0, zmm16
    vpcmpud k1, zmm2, zmm17, 6
    kortestw k1, k1
    jnz     .Ltail

    vmovaps zmm2, zmm19
    vfmadd231ps zmm2, zmm0, zmm18
    vsubps  zmm4, zmm2, zmm19
    vpslld  zmm2, zmm2, 23
    vfnmadd231ps zmm0, zmm4, zmm20
    vfnmadd231ps zmm0, zmm4, zmm21
    vmulps  zmm4, zmm0, zmm0
    vmovaps zmm6, zmm27
    vmovaps zmm8, zmm26
    vfmadd213ps zmm6, zmm4, zmm25
    vfmadd213ps zmm8, zmm4, zmm24
    vfmadd213ps zmm6, zmm4, zmm23
    vfmadd231ps zmm6, zmm8, zmm0
    vfmadd231ps zmm0, zmm4, zmm6
    vaddps  zmm0, zmm0, zmm22
    vmulps  zmm0, zmm0, zmm2
    vmovups [rsi], zmm0
    add     rdi, 64
    add     rsi, 64
    sub     rdx, 16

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
    test    r11d, 1
    jz      .Ldone_no_uf
    vmovss  xmm0, [rip + .Lflt_min]
    vmulss  xmm0, xmm0, xmm0            # raise deferred FE_UNDERFLOW once
.Ldone_no_uf:
    vzeroupper
    ret

# ---------------------------------------------------------------------------
# Scalar fallback: xmm0 = x -> xmm0 = exp(x), returns via jmp r10.
# Preserves rdi, rsi, rdx, rcx, zmm16..zmm27.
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
    vmovaps xmm1, xmm19
    vfmadd231ss xmm1, xmm0, xmm18       # k_magic
    vsubss  xmm2, xmm1, xmm19           # k
    vmovd   r9d, xmm1
    shl     r9d, 23
    vmovd   xmm1, r9d                   # scale
    vfnmadd231ss xmm0, xmm2, xmm20      # x - k*LN2_HI
    vfnmadd231ss xmm0, xmm2, xmm21      # r
    vmulss  xmm2, xmm0, xmm0            # r2
    vmovss  xmm3, [rip + .Lc6]
    vmovss  xmm4, [rip + .Lc5]
    vfmadd213ss xmm3, xmm2, [rip + .Lc4]
    vfmadd213ss xmm3, xmm2, [rip + .Lc2]
    vfmadd213ss xmm4, xmm2, [rip + .Lc3]
    vfmadd231ss xmm3, xmm4, xmm0
    vfmadd231ss xmm0, xmm2, xmm3
    vaddss  xmm0, xmm0, xmm22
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

.size exp_inexact_f32, .-exp_inexact_f32

.section .rodata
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
