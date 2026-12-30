.intel_syntax noprefix
# void log_inexact_f32(const float *x, float *out, size_t n);
#
# rdi = x, rsi = out, rdx = n. out[i] = log(x[i]) within 1 ULP of exact
# (<= 5 ULP vs NumPy AVX-512 SVML _la).
#
# Clean-room AVX-512 (x86-64-v4) IEEE-754 single-precision natural logarithm
# with no lookup table, no division, and no dependency on any C library.
#   Fast path (positive normals 0x00800000 <= bits < 0x7f800000):
#     Checked with unsigned subtract/compare: (uint32)(bits - 0x00800000) < 0x7f000000.
#     tmp = bits - OFF           (OFF = 0x3f3504f3, sqrt(2)/2)
#     e = (int32_t)tmp >> 23     (signed unbiased exponent)
#     m = (tmp & 0x007fffff) + OFF
#     f = m - 1.0f               (exact by Sterbenz lemma)
#     log(1+f) = f + f^2 * (P_even(f^2) + f * P_odd(f^2))  (degree 10)
#     out = fma(e, LN2_HI, fma(e, LN2_LO, log(1+f)))
#
# Main loop processes 32 elements (two 16-lane ZMM vectors) per iteration,
# holding all constants in zmm16..zmm31 with zero memory loads inside the loop.

.text
.globl log_inexact_f32
.type log_inexact_f32, @function
.p2align 6
log_inexact_f32:
    vbroadcastss zmm16, [rip + .Lmin_normal]
    vbroadcastss zmm17, [rip + .Lrange_span]
    vbroadcastss zmm18, [rip + .Loff]
    vbroadcastss zmm19, [rip + .Lmant_mask]
    vbroadcastss zmm20, [rip + .Lone]
    vbroadcastss zmm21, [rip + .Lln2_hi]
    vbroadcastss zmm22, [rip + .Lln2_lo]
    vbroadcastss zmm23, [rip + .Lc2]
    vbroadcastss zmm24, [rip + .Lc3]
    vbroadcastss zmm25, [rip + .Lc4]
    vbroadcastss zmm26, [rip + .Lc5]
    vbroadcastss zmm27, [rip + .Lc6]
    vbroadcastss zmm28, [rip + .Lc7]
    vbroadcastss zmm29, [rip + .Lc8]
    vbroadcastss zmm30, [rip + .Lc9]
    vbroadcastss zmm31, [rip + .Lc10]
    xor     r11d, r11d                  # sticky deferred flags: bit0=DIV0, bit1=INVALID

    cmp     rdx, 32
    jb      .Lvec16

.p2align 6
.Lvec32:
    vmovups zmm0, [rdi]                 # xA
    vmovups zmm1, [rdi + 64]            # xB

    # Positive normal iff (uint32)(bits - 0x00800000) < 0x7f000000.
    vpsubd  zmm2, zmm0, zmm16
    vpsubd  zmm3, zmm1, zmm16
    vpcmpud k1, zmm2, zmm17, 5          # >= 0x7f000000
    vpcmpud k2, zmm3, zmm17, 5
    kortestw k1, k2
    jnz     .Lvec32_patch

    vpsubd  zmm2, zmm0, zmm18           # tmpA
    vpsubd  zmm3, zmm1, zmm18           # tmpB
    vpsrad  zmm4, zmm2, 23              # eiA
    vpsrad  zmm5, zmm3, 23              # eiB
    vcvtdq2ps zmm4, zmm4                # eA
    vcvtdq2ps zmm5, zmm5                # eB
    vpandd  zmm2, zmm2, zmm19
    vpandd  zmm3, zmm3, zmm19
    vpaddd  zmm2, zmm2, zmm18           # mA
    vpaddd  zmm3, zmm3, zmm18           # mB
    vsubps  zmm0, zmm2, zmm20           # fA = mA - 1.0f
    vsubps  zmm1, zmm3, zmm20           # fB = mB - 1.0f

    vmulps  zmm2, zmm0, zmm0            # f2A
    vmulps  zmm3, zmm1, zmm1            # f2B

    # 2-way Horner in f^2 (c2..c10), all coefficients in zmm23..zmm31.
    vmovaps zmm6, zmm31                 # c10
    vmovaps zmm7, zmm31
    vmovaps zmm8, zmm30                 # c9
    vmovaps zmm9, zmm30

    vfmadd213ps zmm6, zmm2, zmm29       # c8
    vfmadd213ps zmm7, zmm3, zmm29
    vfmadd213ps zmm8, zmm2, zmm28       # c7
    vfmadd213ps zmm9, zmm3, zmm28

    vfmadd213ps zmm6, zmm2, zmm27       # c6
    vfmadd213ps zmm7, zmm3, zmm27
    vfmadd213ps zmm8, zmm2, zmm26       # c5
    vfmadd213ps zmm9, zmm3, zmm26

    vfmadd213ps zmm6, zmm2, zmm25       # c4
    vfmadd213ps zmm7, zmm3, zmm25
    vfmadd213ps zmm8, zmm2, zmm24       # c3
    vfmadd213ps zmm9, zmm3, zmm24

    vfmadd213ps zmm6, zmm2, zmm23       # c2
    vfmadd213ps zmm7, zmm3, zmm23

    vfmadd231ps zmm6, zmm8, zmm0        # pA = eA + fA*oA
    vfmadd231ps zmm7, zmm9, zmm1        # pB = eB + fB*oB

    vfmadd231ps zmm0, zmm2, zmm6        # fA + f2A*pA
    vfmadd231ps zmm1, zmm3, zmm7        # fB + f2B*pB
    vfmadd231ps zmm0, zmm4, zmm22       # + eA*LN2_LO
    vfmadd231ps zmm1, zmm5, zmm22       # + eB*LN2_LO
    vfmadd231ps zmm0, zmm4, zmm21       # + eA*LN2_HI
    vfmadd231ps zmm1, zmm5, zmm21       # + eB*LN2_HI

    vmovups [rsi], zmm0
    vmovups [rsi + 64], zmm1
    add     rdi, 128
    add     rsi, 128
    sub     rdx, 32
    cmp     rdx, 32
    jae     .Lvec32
    jmp     .Lvec16

.Lvec32_patch:
    # Save original inputs on stack (safe even when out == x; keeps zmm16..zmm31 intact).
    sub     rsp, 136
    vmovups [rsp], zmm0
    vmovups [rsp + 64], zmm1

    # Sanitize special lanes (k1, k2) to +1.0f (log(1.0f) = +0.0f, zero FP flags).
    vmovaps zmm0{k1}, zmm20
    vmovaps zmm1{k2}, zmm20

    vpsubd  zmm2, zmm0, zmm18
    vpsubd  zmm3, zmm1, zmm18
    vpsrad  zmm4, zmm2, 23
    vpsrad  zmm5, zmm3, 23
    vcvtdq2ps zmm4, zmm4
    vcvtdq2ps zmm5, zmm5
    vpandd  zmm2, zmm2, zmm19
    vpandd  zmm3, zmm3, zmm19
    vpaddd  zmm2, zmm2, zmm18
    vpaddd  zmm3, zmm3, zmm18
    vsubps  zmm0, zmm2, zmm20
    vsubps  zmm1, zmm3, zmm20
    vmulps  zmm2, zmm0, zmm0
    vmulps  zmm3, zmm1, zmm1
    vmovaps zmm6, zmm31
    vmovaps zmm7, zmm31
    vmovaps zmm8, zmm30
    vmovaps zmm9, zmm30
    vfmadd213ps zmm6, zmm2, zmm29
    vfmadd213ps zmm7, zmm3, zmm29
    vfmadd213ps zmm8, zmm2, zmm28
    vfmadd213ps zmm9, zmm3, zmm28
    vfmadd213ps zmm6, zmm2, zmm27
    vfmadd213ps zmm7, zmm3, zmm27
    vfmadd213ps zmm8, zmm2, zmm26
    vfmadd213ps zmm9, zmm3, zmm26
    vfmadd213ps zmm6, zmm2, zmm25
    vfmadd213ps zmm7, zmm3, zmm25
    vfmadd213ps zmm8, zmm2, zmm24
    vfmadd213ps zmm9, zmm3, zmm24
    vfmadd213ps zmm6, zmm2, zmm23
    vfmadd213ps zmm7, zmm3, zmm23
    vfmadd231ps zmm6, zmm8, zmm0
    vfmadd231ps zmm7, zmm9, zmm1
    vfmadd231ps zmm0, zmm2, zmm6
    vfmadd231ps zmm1, zmm3, zmm7
    vfmadd231ps zmm0, zmm4, zmm22
    vfmadd231ps zmm1, zmm5, zmm22
    vfmadd231ps zmm0, zmm4, zmm21
    vfmadd231ps zmm1, zmm5, zmm21

    vmovups zmm2, [rsp]                 # orig xA
    vmovups zmm3, [rsp + 64]            # orig xB
    vbroadcastss zmm6, [rip + .Labs_mask]
    vpandd  zmm4, zmm2, zmm6            # |xA|
    vpandd  zmm5, zmm3, zmm6            # |xB|

    # Handle ±0.0f -> -inf + deferred FE_DIVBYZERO in SIMD.
    vpxord  zmm6, zmm6, zmm6
    vpcmpud k3, zmm4, zmm6, 0           # zeroA
    vpcmpud k4, zmm5, zmm6, 0           # zeroB
    kortestw k3, k4
    jz      .Lvec32_p_no_zero
    or      r11d, 1                     # defer FE_DIVBYZERO
    vbroadcastss zmm6, [rip + .Lneg_inf]
    vmovaps zmm0{k3}, zmm6
    vmovaps zmm1{k4}, zmm6
    kandnw  k1, k3, k1
    kandnw  k2, k4, k2
.Lvec32_p_no_zero:

    # Handle NaNs (|x| > 0x7f800000) in SIMD via masked x + x (quiets sNaN + FE_INVALID).
    vbroadcastss zmm6, [rip + .Linf_bits]
    vpcmpud k3, zmm4, zmm6, 6           # nanA
    vpcmpud k4, zmm5, zmm6, 6           # nanB
    kortestw k3, k4
    jz      .Lvec32_p_no_nan
    vaddps  zmm0{k3}, zmm2, zmm2
    vaddps  zmm1{k4}, zmm3, zmm3
    kandnw  k1, k3, k1
    kandnw  k2, k4, k2
.Lvec32_p_no_nan:

    # Handle negative non-zero non-NaN (0x80000001 <= bits <= 0xff800000) -> qNaN + FE_INVALID.
    vbroadcastss zmm6, [rip + .Lneg_zero_p1]
    vbroadcastss zmm7, [rip + .Lneg_span_m1]
    vpsubd  zmm4, zmm2, zmm6
    vpsubd  zmm5, zmm3, zmm6
    vpcmpud k3, zmm4, zmm7, 2           # negA
    vpcmpud k4, zmm5, zmm7, 2           # negB
    kortestw k3, k4
    jz      .Lvec32_p_no_neg
    or      r11d, 2                     # defer FE_INVALID
    vbroadcastss zmm6, [rip + .Lqnan]
    vmovaps zmm0{k3}, zmm6
    vmovaps zmm1{k4}, zmm6
    kandnw  k1, k3, k1
    kandnw  k2, k4, k2
.Lvec32_p_no_neg:

    vmovups [rsi], zmm0
    vmovups [rsi + 64], zmm1

    # Patch only remaining special lanes (positive subnormals and +inf).
    kortestw k1, k2
    jz      .Lvec32_p_done
    kmovw   ecx, k1
    kmovw   r8d, k2
    shl     r8d, 16
    or      ecx, r8d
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

.Lvec32_p_done:
    add     rsp, 136
    add     rdi, 128
    add     rsi, 128
    sub     rdx, 32
    cmp     rdx, 32
    jae     .Lvec32

.Lvec16:
    cmp     rdx, 16
    jb      .Ltail

    vmovups zmm0, [rdi]
    vpsubd  zmm2, zmm0, zmm16
    vpcmpud k1, zmm2, zmm17, 5
    kortestw k1, k1
    jnz     .Ltail

    vpsubd  zmm2, zmm0, zmm18
    vpsrad  zmm4, zmm2, 23
    vcvtdq2ps zmm4, zmm4
    vpandd  zmm2, zmm2, zmm19
    vpaddd  zmm2, zmm2, zmm18
    vsubps  zmm0, zmm2, zmm20
    vmulps  zmm2, zmm0, zmm0
    vmovaps zmm6, zmm31
    vmovaps zmm8, zmm30
    vfmadd213ps zmm6, zmm2, zmm29
    vfmadd213ps zmm8, zmm2, zmm28
    vfmadd213ps zmm6, zmm2, zmm27
    vfmadd213ps zmm8, zmm2, zmm26
    vfmadd213ps zmm6, zmm2, zmm25
    vfmadd213ps zmm8, zmm2, zmm24
    vfmadd213ps zmm6, zmm2, zmm23
    vfmadd231ps zmm6, zmm8, zmm0
    vfmadd231ps zmm0, zmm2, zmm6
    vfmadd231ps zmm0, zmm4, zmm22
    vfmadd231ps zmm0, zmm4, zmm21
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
    jz      .Ldone_no_div0
    vmovss  xmm0, [rip + .Lneg_one]
    vxorps  xmm1, xmm1, xmm1
    vdivss  xmm0, xmm0, xmm1            # raise deferred FE_DIVBYZERO once
.Ldone_no_div0:
    test    r11d, 2
    jz      .Ldone_no_inv
    vxorps  xmm0, xmm0, xmm0
    vdivss  xmm0, xmm0, xmm0            # raise deferred FE_INVALID once
.Ldone_no_inv:
    vzeroupper
    ret

# ---------------------------------------------------------------------------
# Scalar fallback: xmm0 = x -> xmm0 = log(x), returns via jmp r10.
# Preserves rdi, rsi, rdx, rcx, zmm16..zmm31.
# ---------------------------------------------------------------------------
.Lscalar:
    vmovd   eax, xmm0
    mov     r8d, eax
    and     r8d, 0x7fffffff
    test    r8d, r8d
    jz      .Lsc_zero
    cmp     r8d, 0x7f800000
    ja      .Lsc_nan
    test    eax, eax
    js      .Lsc_neg
    cmp     eax, 0x7f800000
    je      .Lsc_ret                    # +inf -> +inf

    xor     r9d, r9d
    cmp     eax, 0x00800000
    jae     .Lsc_norm
    vmulss  xmm0, xmm0, [rip + .Lscale_2_24]
    vmovd   eax, xmm0
    mov     r9d, -24

.Lsc_norm:
    sub     eax, 0x3f3504f3
    mov     r8d, eax
    sar     r8d, 23
    add     r8d, r9d
    vcvtsi2ss xmm4, xmm4, r8d
    and     eax, 0x007fffff
    add     eax, 0x3f3504f3
    vmovd   xmm0, eax
    vsubss  xmm0, xmm0, xmm20           # f = m - 1.0f
    vmulss  xmm2, xmm0, xmm0            # f2
    vmovss  xmm6, [rip + .Lc10]
    vmovss  xmm7, [rip + .Lc9]
    vfmadd213ss xmm6, xmm2, [rip + .Lc8]
    vfmadd213ss xmm7, xmm2, [rip + .Lc7]
    vfmadd213ss xmm6, xmm2, [rip + .Lc6]
    vfmadd213ss xmm7, xmm2, [rip + .Lc5]
    vfmadd213ss xmm6, xmm2, [rip + .Lc4]
    vfmadd213ss xmm7, xmm2, [rip + .Lc3]
    vfmadd213ss xmm6, xmm2, [rip + .Lc2]
    vfmadd231ss xmm6, xmm7, xmm0
    vfmadd231ss xmm0, xmm2, xmm6
    vfmadd231ss xmm0, xmm4, xmm22
    vfmadd231ss xmm0, xmm4, xmm21
.Lsc_ret:
    jmp     r10

.Lsc_zero:
    vmovss  xmm0, [rip + .Lneg_one]
    vxorps  xmm1, xmm1, xmm1
    vdivss  xmm0, xmm0, xmm1
    jmp     r10

.Lsc_neg:
    vxorps  xmm0, xmm0, xmm0
    vdivss  xmm0, xmm0, xmm0
    jmp     r10

.Lsc_nan:
    vaddss  xmm0, xmm0, xmm0
    jmp     r10

.size log_inexact_f32, .-log_inexact_f32

.section .rodata
.p2align 2
.Lmin_normal:  .long 0x00800000
.Lrange_span:  .long 0x7f000000
.Loff:         .long 0x3f3504f3
.Lmant_mask:   .long 0x007fffff
.Lone:         .long 0x3f800000
.Lneg_one:     .long 0xbf800000
.Labs_mask:    .long 0x7fffffff
.Linf_bits:    .long 0x7f800000
.Lneg_inf:     .long 0xff800000
.Lqnan:        .long 0xffc00000
.Lneg_zero_p1: .long 0x80000001
.Lneg_span_m1: .long 0x7f7fffff
.Lln2_hi:      .long 0x3f317200
.Lln2_lo:      .long 0x35bfbe8e
.Lscale_2_24:  .long 0x4b800000
.Lc2:          .long 0xbefffffc
.Lc3:          .long 0x3eaaaaa8
.Lc4:          .long 0xbe800214
.Lc5:          .long 0x3e4cd23c
.Lc6:          .long 0xbe2a13d7
.Lc7:          .long 0x3e113415
.Lc8:          .long 0xbe0795d0
.Lc9:          .long 0x3e043eb5
.Lc10:         .long 0xbd9c7423

.section .note.GNU-stack,"",@progbits
