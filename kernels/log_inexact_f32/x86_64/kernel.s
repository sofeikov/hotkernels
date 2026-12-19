.intel_syntax noprefix
# void log_inexact_f32(const float *x, float *out, size_t n);
#
# rdi = x, rsi = out, rdx = n. out[i] = log(x[i]) within 1 ULP of exact
# (<= 4 ULP vs NumPy on x86-64).
#
# Clean-room IEEE-754 single-precision natural logarithm with no lookup table,
# no division, and no dependency on any C library.
#   Fast path (positive normals 0x00800000 <= bits < 0x7f800000):
#     Checked with two signed compares: (bits > 0x007fffff) & (0x7f800000 > bits).
#     tmp = bits - OFF           (OFF = 0x3f3504f3, sqrt(2)/2)
#     e = (int32_t)tmp >> 23     (signed unbiased exponent)
#     m = (tmp & 0x007fffff) + OFF
#     f = m - 1.0f               (exact by Sterbenz lemma)
#     log(1+f) = f + f^2 * (P_even(f^2) + f * P_odd(f^2))  (degree 10)
#     out = fma(e, LN2_HI, fma(e, LN2_LO, log(1+f)))
#   Main loop processes 16 elements (two 8-lane AVX2 vectors) per iteration,
#   loading both inputs before storing outputs so out may alias x safely.

.text
.globl log_inexact_f32
.type log_inexact_f32, @function
.p2align 4
log_inexact_f32:
    vbroadcastss ymm15, [rip + .Lmin_norm_m1]
    vbroadcastss ymm14, [rip + .Linf_bits]
    vbroadcastss ymm13, [rip + .Loff]
    vbroadcastss ymm12, [rip + .Lmant_mask]
    vbroadcastss ymm11, [rip + .Lone]
    vbroadcastss ymm10, [rip + .Lln2_hi]
    vbroadcastss ymm9,  [rip + .Lln2_lo]

    cmp     rdx, 16
    jb      .Lvec8

.p2align 4
.Lvec16:
    vmovups ymm0, [rdi]                 # xA
    vmovups ymm1, [rdi + 32]            # xB

    # Positive normal iff (bits > 0x007fffff) AND (0x7f800000 > bits).
    vpcmpgtd ymm2, ymm0, ymm15
    vpcmpgtd ymm3, ymm14, ymm0
    vpand   ymm2, ymm2, ymm3
    vpcmpgtd ymm4, ymm1, ymm15
    vpcmpgtd ymm5, ymm14, ymm1
    vpand   ymm4, ymm4, ymm5
    vpand   ymm2, ymm2, ymm4
    vmovmskps eax, ymm2
    cmp     eax, 0xff
    jne     .Lvec16_slow

    vpsubd  ymm2, ymm0, ymm13           # tmpA
    vpsubd  ymm3, ymm1, ymm13           # tmpB
    vpsrad  ymm4, ymm2, 23              # eiA
    vpsrad  ymm5, ymm3, 23              # eiB
    vcvtdq2ps ymm4, ymm4                # eA
    vcvtdq2ps ymm5, ymm5                # eB
    vpand   ymm2, ymm2, ymm12
    vpand   ymm3, ymm3, ymm12
    vpaddd  ymm2, ymm2, ymm13           # mA
    vpaddd  ymm3, ymm3, ymm13           # mB
    vsubps  ymm0, ymm2, ymm11           # fA = mA - 1.0f
    vsubps  ymm1, ymm3, ymm11           # fB = mB - 1.0f

    vmulps  ymm2, ymm0, ymm0            # f2A
    vmulps  ymm3, ymm1, ymm1            # f2B

    # 2-way Horner in f^2 (c2..c10).
    vmovaps ymm6, [rip + .Lc10_v]
    vmovaps ymm8, [rip + .Lc9_v]
    vmovaps ymm7, ymm6
    vmovaps ymm15, ymm8

    vfmadd213ps ymm6, ymm2, [rip + .Lc8_v]
    vfmadd213ps ymm7, ymm3, [rip + .Lc8_v]
    vfmadd213ps ymm8, ymm2, [rip + .Lc7_v]
    vfmadd213ps ymm15, ymm3, [rip + .Lc7_v]

    vfmadd213ps ymm6, ymm2, [rip + .Lc6_v]
    vfmadd213ps ymm7, ymm3, [rip + .Lc6_v]
    vfmadd213ps ymm8, ymm2, [rip + .Lc5_v]
    vfmadd213ps ymm15, ymm3, [rip + .Lc5_v]

    vfmadd213ps ymm6, ymm2, [rip + .Lc4_v]
    vfmadd213ps ymm7, ymm3, [rip + .Lc4_v]
    vfmadd213ps ymm8, ymm2, [rip + .Lc3_v]
    vfmadd213ps ymm15, ymm3, [rip + .Lc3_v]

    vfmadd213ps ymm6, ymm2, [rip + .Lc2_v]
    vfmadd213ps ymm7, ymm3, [rip + .Lc2_v]

    vfmadd231ps ymm6, ymm8, ymm0        # pA = eA + fA*oA
    vfmadd231ps ymm7, ymm15, ymm1       # pB = eB + fB*oB

    vfmadd231ps ymm0, ymm2, ymm6        # fA + f2A*pA
    vfmadd231ps ymm1, ymm3, ymm7        # fB + f2B*pB
    vfmadd231ps ymm0, ymm4, ymm9        # + eA*LN2_LO
    vfmadd231ps ymm1, ymm5, ymm9        # + eB*LN2_LO
    vfmadd231ps ymm0, ymm4, ymm10       # + eA*LN2_HI
    vfmadd231ps ymm1, ymm5, ymm10       # + eB*LN2_HI

    vbroadcastss ymm15, [rip + .Lmin_norm_m1]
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
    vpcmpgtd ymm2, ymm0, ymm15
    vpcmpgtd ymm3, ymm14, ymm0
    vpand   ymm2, ymm2, ymm3
    vmovmskps eax, ymm2
    cmp     eax, 0xff
    jne     .Ltail

    vpsubd  ymm2, ymm0, ymm13
    vpsrad  ymm4, ymm2, 23
    vcvtdq2ps ymm4, ymm4
    vpand   ymm2, ymm2, ymm12
    vpaddd  ymm2, ymm2, ymm13
    vsubps  ymm0, ymm2, ymm11
    vmulps  ymm2, ymm0, ymm0
    vmovaps ymm6, [rip + .Lc10_v]
    vmovaps ymm8, [rip + .Lc9_v]
    vfmadd213ps ymm6, ymm2, [rip + .Lc8_v]
    vfmadd213ps ymm8, ymm2, [rip + .Lc7_v]
    vfmadd213ps ymm6, ymm2, [rip + .Lc6_v]
    vfmadd213ps ymm8, ymm2, [rip + .Lc5_v]
    vfmadd213ps ymm6, ymm2, [rip + .Lc4_v]
    vfmadd213ps ymm8, ymm2, [rip + .Lc3_v]
    vfmadd213ps ymm6, ymm2, [rip + .Lc2_v]
    vfmadd231ps ymm6, ymm8, ymm0
    vfmadd231ps ymm0, ymm2, ymm6
    vfmadd231ps ymm0, ymm4, ymm9
    vfmadd231ps ymm0, ymm4, ymm10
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

.Lvec16_slow:
    mov     rcx, 16
.Lvec16_sl:
    vmovss  xmm0, [rdi]
    lea     r10, [rip + .Lvec16_sr]
    jmp     .Lscalar
.Lvec16_sr:
    vmovss  [rsi], xmm0
    add     rdi, 4
    add     rsi, 4
    dec     rcx
    jnz     .Lvec16_sl
    sub     rdx, 16
    cmp     rdx, 16
    jae     .Lvec16
    jmp     .Lvec8

# ---------------------------------------------------------------------------
# Scalar fallback: xmm0 = x -> xmm0 = log(x), returns via jmp r10.
# Preserves rdi, rsi, rdx, rcx, ymm9..ymm15.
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
    vsubss  xmm0, xmm0, xmm11           # f = m - 1.0f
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
    vfmadd231ss xmm0, xmm4, xmm9
    vfmadd231ss xmm0, xmm4, xmm10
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

.section .rodata
.p2align 5
.Lc2_v:  .fill 8, 4, 0xbefffffc
.Lc3_v:  .fill 8, 4, 0x3eaaaaa8
.Lc4_v:  .fill 8, 4, 0xbe800214
.Lc5_v:  .fill 8, 4, 0x3e4cd23c
.Lc6_v:  .fill 8, 4, 0xbe2a13d7
.Lc7_v:  .fill 8, 4, 0x3e113415
.Lc8_v:  .fill 8, 4, 0xbe0795d0
.Lc9_v:  .fill 8, 4, 0x3e043eb5
.Lc10_v: .fill 8, 4, 0xbd9c7423
.p2align 2
.Lmin_norm_m1: .long 0x007fffff
.Linf_bits:    .long 0x7f800000
.Loff:         .long 0x3f3504f3
.Lmant_mask:   .long 0x007fffff
.Lone:         .long 0x3f800000
.Lneg_one:     .long 0xbf800000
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
