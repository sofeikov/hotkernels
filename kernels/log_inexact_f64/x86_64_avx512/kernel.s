.intel_syntax noprefix
# void log_inexact_f64(const double *x, double *out, size_t n);
#
# rdi = x, rsi = out, rdx = n. out[i] = log(x[i]) within 1 ULP.
#
# Clean-room AVX-512 (x86-64-v4) table-free IEEE-754 double-precision natural
# logarithm. Main loop processes 16 elements (two 8-lane ZMM vectors) per
# iteration using vcvtqq2pd (AVX-512DQ) for direct int64->double exponent
# conversion, unsigned range check (x - DBL_MIN < INF - DBL_MIN), and all hot
# constants held in zmm16..zmm31. Out may alias x exactly.

.text
.globl log_inexact_f64
.type log_inexact_f64, @function
.p2align 6
log_inexact_f64:
    vbroadcastsd zmm16, [rip + .Lmin_normal]
    vbroadcastsd zmm17, [rip + .Lrange_span]
    vbroadcastsd zmm18, [rip + .Lnorm_bias]
    vbroadcastsd zmm19, [rip + .Lbias]
    vbroadcastsd zmm20, [rip + .Lmant_mask]
    vbroadcastsd zmm21, [rip + .Lsqrt2_half]
    vbroadcastsd zmm22, [rip + .Lone]
    vbroadcastsd zmm23, [rip + .Ltwo]
    vbroadcastsd zmm24, [rip + .Lln2_hi]
    vbroadcastsd zmm25, [rip + .Lln2_lo]
    vbroadcastsd zmm26, [rip + .Lc0]
    vbroadcastsd zmm27, [rip + .Lc1]
    vbroadcastsd zmm28, [rip + .Lc2]
    vbroadcastsd zmm29, [rip + .Lc3]
    vbroadcastsd zmm30, [rip + .Lc4]
    vbroadcastsd zmm31, [rip + .Lc5]

    cmp     rdx, 16
    jb      .Lvec8

.p2align 6
.Lvec16:
    vmovupd zmm0, [rdi]                 # xA
    vmovupd zmm1, [rdi + 64]            # xB

    # Normal positive iff (uint64)(bits - DBL_MIN) < (INF - DBL_MIN).
    vpsubq  zmm2, zmm0, zmm16
    vpsubq  zmm3, zmm1, zmm16
    vpcmpuq k1, zmm2, zmm17, 5          # >= RANGE_SPAN (neg, 0, sub, inf, NaN)
    vpcmpuq k2, zmm3, zmm17, 5
    kortestw k1, k2
    jnz     .Lvec16_slow

    # Normalize x = 2^k * m, m in [sqrt(2)/2, sqrt(2)].
    vpaddq  zmm2, zmm0, zmm18           # biasedA
    vpaddq  zmm3, zmm1, zmm18           # biasedB
    vpsrlq  zmm4, zmm2, 52
    vpsrlq  zmm5, zmm3, 52
    vpsubq  zmm4, zmm4, zmm19           # kA (int64)
    vpsubq  zmm5, zmm5, zmm19           # kB (int64)
    vcvtqq2pd zmm10, zmm4               # kA (double)
    vcvtqq2pd zmm11, zmm5               # kB (double)

    vpandq  zmm2, zmm2, zmm20
    vpandq  zmm3, zmm3, zmm20
    vpaddq  zmm2, zmm2, zmm21           # mA
    vpaddq  zmm3, zmm3, zmm21           # mB

    vsubpd  zmm0, zmm2, zmm22           # fA = mA - 1.0
    vsubpd  zmm1, zmm3, zmm22           # fB = mB - 1.0
    vaddpd  zmm2, zmm23, zmm0           # s_hiA = 2.0 + fA
    vaddpd  zmm3, zmm23, zmm1           # s_hiB = 2.0 + fB
    vsubpd  zmm6, zmm23, zmm2
    vsubpd  zmm7, zmm23, zmm3
    vaddpd  zmm6, zmm6, zmm0            # s_loA
    vaddpd  zmm7, zmm7, zmm1            # s_loB
    vdivpd  zmm4, zmm22, zmm2           # inv_sA = 1.0 / s_hiA
    vdivpd  zmm5, zmm22, zmm3           # inv_sB = 1.0 / s_hiB
    vmulpd  zmm8, zmm0, zmm4            # uA
    vmulpd  zmm9, zmm1, zmm5            # uB
    vfnmadd231pd zmm0, zmm8, zmm2       # fA - uA*s_hiA
    vfnmadd231pd zmm1, zmm9, zmm3       # fB - uB*s_hiB
    vfnmadd231pd zmm0, zmm8, zmm6       # - uA*s_loA
    vfnmadd231pd zmm1, zmm9, zmm7       # - uB*s_loB
    vmulpd  zmm0, zmm0, zmm4            # u_loA
    vmulpd  zmm1, zmm1, zmm5            # u_loB

    vmulpd  zmm2, zmm8, zmm8            # tA = uA^2
    vmulpd  zmm3, zmm9, zmm9            # tB = uB^2
    vmulpd  zmm4, zmm2, zmm2            # t2A
    vmulpd  zmm5, zmm3, zmm3            # t2B

    # 2-way Horner for P(t) using embedded broadcast for c6..c9.
    vbroadcastsd zmm6, [rip + .Lc8]
    vbroadcastsd zmm12, [rip + .Lc9]
    vmovapd zmm7, zmm6
    vmovapd zmm13, zmm12

    vfmadd213pd zmm6, zmm4, [rip + .Lc6]{1to8}
    vfmadd213pd zmm7, zmm5, [rip + .Lc6]{1to8}
    vfmadd213pd zmm12, zmm4, [rip + .Lc7]{1to8}
    vfmadd213pd zmm13, zmm5, [rip + .Lc7]{1to8}

    vfmadd213pd zmm6, zmm4, zmm30       # c4
    vfmadd213pd zmm7, zmm5, zmm30
    vfmadd213pd zmm12, zmm4, zmm31      # c5
    vfmadd213pd zmm13, zmm5, zmm31

    vfmadd213pd zmm6, zmm4, zmm28       # c2
    vfmadd213pd zmm7, zmm5, zmm28
    vfmadd213pd zmm12, zmm4, zmm29      # c3
    vfmadd213pd zmm13, zmm5, zmm29

    vfmadd213pd zmm6, zmm4, zmm26       # c0
    vfmadd213pd zmm7, zmm5, zmm26
    vfmadd213pd zmm12, zmm4, zmm27      # c1
    vfmadd213pd zmm13, zmm5, zmm27

    vfmadd213pd zmm12, zmm2, zmm6       # P(tA)
    vfmadd213pd zmm13, zmm3, zmm7       # P(tB)

    vaddpd  zmm8, zmm8, zmm8            # wA = 2*uA
    vaddpd  zmm9, zmm9, zmm9            # wB = 2*uB
    vaddpd  zmm0, zmm0, zmm0            # w_loA
    vaddpd  zmm1, zmm1, zmm1            # w_loB
    vmulpd  zmm2, zmm8, zmm2            # wA*tA
    vmulpd  zmm3, zmm9, zmm3            # wB*tB
    vfmadd231pd zmm0, zmm2, zmm12       # polyA
    vfmadd231pd zmm1, zmm3, zmm13       # polyB

    # Reconstruct: FastTwoSum(k*LN2_HI, w) + (poly + k*LN2_LO)
    vmulpd  zmm2, zmm10, zmm24          # hiA
    vmulpd  zmm3, zmm11, zmm24          # hiB
    vmulpd  zmm10, zmm10, zmm25         # lo_kA
    vmulpd  zmm11, zmm11, zmm25         # lo_kB
    vaddpd  zmm4, zmm2, zmm8            # shA
    vaddpd  zmm5, zmm3, zmm9            # shB
    vsubpd  zmm2, zmm2, zmm4
    vsubpd  zmm3, zmm3, zmm5
    vaddpd  zmm2, zmm2, zmm8            # slA
    vaddpd  zmm3, zmm3, zmm9            # slB
    vaddpd  zmm0, zmm0, zmm10
    vaddpd  zmm1, zmm1, zmm11
    vaddpd  zmm0, zmm2, zmm0
    vaddpd  zmm1, zmm3, zmm1
    vaddpd  zmm0, zmm4, zmm0
    vaddpd  zmm1, zmm5, zmm1

    vmovupd [rsi], zmm0
    vmovupd [rsi + 64], zmm1
    add     rdi, 128
    add     rsi, 128
    sub     rdx, 16
    cmp     rdx, 16
    jae     .Lvec16
    jmp     .Lvec8

.Lvec16_slow:
    mov     r8d, 16
.Lvec16_slow_loop:
    vmovsd  xmm0, [rdi]
    lea     r11, [rip + .Lvec16_slow_ret]
    jmp     .Lscalar
.Lvec16_slow_ret:
    vmovsd  [rsi], xmm0
    add     rdi, 8
    add     rsi, 8
    dec     r8d
    jnz     .Lvec16_slow_loop
    sub     rdx, 16
    cmp     rdx, 16
    jae     .Lvec16

.Lvec8:
    cmp     rdx, 8
    jb      .Ltail

    vmovupd zmm0, [rdi]
    vpsubq  zmm2, zmm0, zmm16
    vpcmpuq k1, zmm2, zmm17, 5
    kortestw k1, k1
    jnz     .Ltail

    vpaddq  zmm2, zmm0, zmm18
    vpsrlq  zmm4, zmm2, 52
    vpsubq  zmm4, zmm4, zmm19
    vcvtqq2pd zmm10, zmm4
    vpandq  zmm2, zmm2, zmm20
    vpaddq  zmm2, zmm2, zmm21

    vsubpd  zmm0, zmm2, zmm22
    vaddpd  zmm2, zmm23, zmm0
    vsubpd  zmm6, zmm23, zmm2
    vaddpd  zmm6, zmm6, zmm0
    vdivpd  zmm4, zmm22, zmm2
    vmulpd  zmm8, zmm0, zmm4
    vfnmadd231pd zmm0, zmm8, zmm2
    vfnmadd231pd zmm0, zmm8, zmm6
    vmulpd  zmm0, zmm0, zmm4

    vmulpd  zmm2, zmm8, zmm8
    vmulpd  zmm4, zmm2, zmm2

    vbroadcastsd zmm6, [rip + .Lc8]
    vbroadcastsd zmm12, [rip + .Lc9]
    vfmadd213pd zmm6, zmm4, [rip + .Lc6]{1to8}
    vfmadd213pd zmm12, zmm4, [rip + .Lc7]{1to8}
    vfmadd213pd zmm6, zmm4, zmm30
    vfmadd213pd zmm12, zmm4, zmm31
    vfmadd213pd zmm6, zmm4, zmm28
    vfmadd213pd zmm12, zmm4, zmm29
    vfmadd213pd zmm6, zmm4, zmm26
    vfmadd213pd zmm12, zmm4, zmm27
    vfmadd213pd zmm12, zmm2, zmm6

    vaddpd  zmm8, zmm8, zmm8
    vaddpd  zmm0, zmm0, zmm0
    vmulpd  zmm2, zmm8, zmm2
    vfmadd231pd zmm0, zmm2, zmm12

    vmulpd  zmm2, zmm10, zmm24
    vmulpd  zmm10, zmm10, zmm25
    vaddpd  zmm4, zmm2, zmm8
    vsubpd  zmm2, zmm2, zmm4
    vaddpd  zmm2, zmm2, zmm8
    vaddpd  zmm0, zmm0, zmm10
    vaddpd  zmm0, zmm2, zmm0
    vaddpd  zmm0, zmm4, zmm0

    vmovupd [rsi], zmm0
    add     rdi, 64
    add     rsi, 64
    sub     rdx, 8

.Ltail:
    test    rdx, rdx
    jz      .Ldone
.Ltail_loop:
    vmovsd  xmm0, [rdi]
    lea     r11, [rip + .Ltail_ret]
    jmp     .Lscalar
.Ltail_ret:
    vmovsd  [rsi], xmm0
    add     rdi, 8
    add     rsi, 8
    dec     rdx
    jnz     .Ltail_loop

.Ldone:
    vzeroupper
    ret

# Scalar fallback: xmm0 = x -> xmm0 = log(x), jumps to r11.
# Preserves rdi, rsi, rdx, r8, zmm16..zmm31.
.Lscalar:
    vmovq   rax, xmm0
    xor     r9d, r9d
    movabs  r10, 0x7fffffffffffffff
    mov     rcx, rax
    and     rcx, r10
    movabs  r10, 0x7ff0000000000000
    cmp     rcx, r10
    ja      .Ls_nan
    test    rcx, rcx
    jz      .Ls_zero
    test    rax, rax
    js      .Ls_neg
    cmp     rax, r10
    je      .Ls_ret
    movabs  r10, 0x0010000000000000
    cmp     rax, r10
    jae     .Ls_norm
    vmulsd  xmm0, xmm0, [rip + .Ltwo54]
    vmovq   rax, xmm0
    mov     r9, -54

.Ls_norm:
    movabs  r10, 0x00095f619980c433
    add     rax, r10
    mov     rcx, rax
    sar     rcx, 52
    sub     rcx, 1023
    add     rcx, r9
    vcvtsi2sd xmm3, xmm3, rcx           # k
    movabs  r10, 0x000fffffffffffff
    and     rax, r10
    movabs  r10, 0x3fe6a09e667f3bcd
    add     rax, r10
    vmovq   xmm2, rax                   # m

    vmovsd  xmm9, [rip + .Lone]
    vmovsd  xmm10, [rip + .Ltwo]
    vsubsd  xmm0, xmm2, xmm9            # f
    vaddsd  xmm2, xmm10, xmm0           # s_hi
    vsubsd  xmm6, xmm10, xmm2
    vaddsd  xmm6, xmm6, xmm0            # s_lo
    vdivsd  xmm4, xmm9, xmm2            # inv_s
    vmulsd  xmm5, xmm0, xmm4            # u
    vfnmadd231sd xmm0, xmm5, xmm2
    vfnmadd231sd xmm0, xmm5, xmm6
    vmulsd  xmm0, xmm0, xmm4            # u_lo
    vmulsd  xmm2, xmm5, xmm5            # t
    vmulsd  xmm4, xmm2, xmm2            # t2

    vmovsd  xmm6, [rip + .Lc8]
    vmovsd  xmm7, [rip + .Lc9]
    vfmadd213sd xmm6, xmm4, [rip + .Lc6]
    vfmadd213sd xmm7, xmm4, [rip + .Lc7]
    vfmadd213sd xmm6, xmm4, [rip + .Lc4]
    vfmadd213sd xmm7, xmm4, [rip + .Lc5]
    vfmadd213sd xmm6, xmm4, [rip + .Lc2]
    vfmadd213sd xmm7, xmm4, [rip + .Lc3]
    vfmadd213sd xmm6, xmm4, [rip + .Lc0]
    vfmadd213sd xmm7, xmm4, [rip + .Lc1]
    vfmadd213sd xmm7, xmm2, xmm6

    vaddsd  xmm5, xmm5, xmm5
    vaddsd  xmm0, xmm0, xmm0
    vmulsd  xmm2, xmm5, xmm2
    vfmadd231sd xmm0, xmm2, xmm7

    vmulsd  xmm2, xmm3, [rip + .Lln2_hi]
    vmulsd  xmm3, xmm3, [rip + .Lln2_lo]
    vaddsd  xmm4, xmm2, xmm5
    vsubsd  xmm2, xmm2, xmm4
    vaddsd  xmm2, xmm2, xmm5
    vaddsd  xmm0, xmm0, xmm3
    vaddsd  xmm0, xmm2, xmm0
    vaddsd  xmm0, xmm4, xmm0
    jmp     r11

.Ls_zero:
    vmovsd  xmm0, [rip + .Lneg_one]
    vxorpd  xmm1, xmm1, xmm1
    vdivsd  xmm0, xmm0, xmm1
    jmp     r11

.Ls_neg:
    vxorpd  xmm0, xmm0, xmm0
    vdivsd  xmm0, xmm0, xmm0
    jmp     r11

.Ls_nan:
    vaddsd  xmm0, xmm0, xmm0
.Ls_ret:
    jmp     r11

.size log_inexact_f64, .-log_inexact_f64

.section .rodata
.p2align 3
.Lmin_normal: .quad 0x0010000000000000
.Lrange_span: .quad 0x7fe0000000000000
.Lnorm_bias:  .quad 0x00095f619980c433
.Lbias:       .quad 1023
.Lmant_mask:  .quad 0x000fffffffffffff
.Lsqrt2_half: .quad 0x3fe6a09e667f3bcd
.Lone:        .quad 0x3ff0000000000000
.Ltwo:        .quad 0x4000000000000000
.Lneg_one:    .quad 0xbff0000000000000
.Ltwo54:      .quad 0x4350000000000000
.Lln2_hi:     .quad 0x3fe62e42fefa39ef
.Lln2_lo:     .quad 0x3c7abc9e3b39803f
.Lc0: .quad 0x3fd5555555555555
.Lc1: .quad 0x3fc999999999999a
.Lc2: .quad 0x3fc2492492492485
.Lc3: .quad 0x3fbc71c71c71f27e
.Lc4: .quad 0x3fb745d17437c77f
.Lc5: .quad 0x3fb3b13b261b979b
.Lc6: .quad 0x3fb1110b8aadee51
.Lc7: .quad 0x3fae202a01d15e37
.Lc8: .quad 0x3faab832a95c2cbb
.Lc9: .quad 0x3fabee05de7df1f6

.section .note.GNU-stack,"",@progbits
