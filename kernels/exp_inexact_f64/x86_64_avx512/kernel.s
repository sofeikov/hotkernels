.intel_syntax noprefix
# void exp_inexact_f64(const double *x, double *out, size_t n);
#
# rdi = x, rsi = out, rdx = n. out[i] = exp(x[i]) within 1 ULP.
#
# Clean-room AVX-512 (x86-64-v4) IEEE-754 double-precision exp with no lookup
# table and no dependency on any C library. For |x| <= 708.0:
#   k_magic = fma(x, INV_LN2, MAGIC_BIAS)   (MAGIC_BIAS = 1.5*2^52 + 1023)
#   k = k_magic - MAGIC_BIAS
#   scale = bits(k_magic) << 52             (exact 2^k)
#   r = (x - k*LN2_HI) - k*LN2_LO           (|r| <= ln(2)/2)
#   exp(r) = 1 + r + r^2 * (P_even(r^2) + r * P_odd(r^2))  (degree 11)
#   out = exp(r) * scale
#
# Main loop processes 16 elements (two 8-lane ZMM vectors) per iteration,
# holding hot constants permanently in zmm16..zmm31 and loading both inputs
# before storing so out may alias x safely. Any lane with |x| > 708.0 or NaN
# is caught via unsigned integer compare into opmask registers k1/k2 before
# any FP instruction and routed to .Lscalar.

.text
.globl exp_inexact_f64
.type exp_inexact_f64, @function
.p2align 6
exp_inexact_f64:
    vbroadcastsd zmm16, [rip + .Labs_mask]
    vbroadcastsd zmm17, [rip + .Lfast_max]
    vbroadcastsd zmm18, [rip + .Linv_ln2]
    vbroadcastsd zmm19, [rip + .Lmagic_bias]
    vbroadcastsd zmm20, [rip + .Lln2_hi]
    vbroadcastsd zmm21, [rip + .Lln2_lo]
    vbroadcastsd zmm22, [rip + .Lone]
    vbroadcastsd zmm23, [rip + .Lc2]
    vbroadcastsd zmm24, [rip + .Lc3]
    vbroadcastsd zmm25, [rip + .Lc4]
    vbroadcastsd zmm26, [rip + .Lc5]
    vbroadcastsd zmm27, [rip + .Lc6]
    vbroadcastsd zmm28, [rip + .Lc7]
    vbroadcastsd zmm29, [rip + .Lc8]
    vbroadcastsd zmm30, [rip + .Lc9]
    vbroadcastsd zmm31, [rip + .Lc10]

    cmp     rdx, 16
    jb      .Lvec8

.p2align 6
.Lvec16:
    vmovupd zmm0, [rdi]                 # xA
    vmovupd zmm1, [rdi + 64]            # xB

    vpandq  zmm2, zmm0, zmm16           # |xA|
    vpandq  zmm3, zmm1, zmm16           # |xB|
    vpcmpuq k1, zmm2, zmm17, 6          # |xA| > 708.0 (NaN > finite)
    vpcmpuq k2, zmm3, zmm17, 6          # |xB| > 708.0
    kortestw k1, k2
    jnz     .Lvec16_slow

    vmovapd zmm2, zmm19
    vmovapd zmm3, zmm19
    vfmadd231pd zmm2, zmm0, zmm18       # k_magicA
    vfmadd231pd zmm3, zmm1, zmm18       # k_magicB

    vsubpd  zmm4, zmm2, zmm19           # kA
    vsubpd  zmm5, zmm3, zmm19           # kB
    vpsllq  zmm2, zmm2, 52              # scaleA = 2^kA
    vpsllq  zmm3, zmm3, 52              # scaleB = 2^kB

    vfnmadd231pd zmm0, zmm4, zmm20      # xA - kA*LN2_HI
    vfnmadd231pd zmm1, zmm5, zmm20      # xB - kB*LN2_HI
    vfnmadd231pd zmm0, zmm4, zmm21      # rA
    vfnmadd231pd zmm1, zmm5, zmm21      # rB

    vmulpd  zmm4, zmm0, zmm0            # r2A
    vmulpd  zmm5, zmm1, zmm1            # r2B

    # 2-way Horner: even (c12,c10,c8,c6,c4,c2) in zmm6/7, odd (c11,c9,c7,c5,c3) in zmm8/9.
    vbroadcastsd zmm6, [rip + .Lc12]
    vbroadcastsd zmm8, [rip + .Lc11]
    vmovapd zmm7, zmm6
    vmovapd zmm9, zmm8

    vfmadd213pd zmm6, zmm4, zmm31       # c10 + r2A*c12
    vfmadd213pd zmm7, zmm5, zmm31       # c10 + r2B*c12
    vfmadd213pd zmm8, zmm4, zmm30       # c9 + r2A*c11
    vfmadd213pd zmm9, zmm5, zmm30       # c9 + r2B*c11

    vfmadd213pd zmm6, zmm4, zmm29       # c8 + r2A*eA
    vfmadd213pd zmm7, zmm5, zmm29       # c8 + r2B*eB
    vfmadd213pd zmm8, zmm4, zmm28       # c7 + r2A*oA
    vfmadd213pd zmm9, zmm5, zmm28       # c7 + r2B*oB

    vfmadd213pd zmm6, zmm4, zmm27       # c6 + r2A*eA
    vfmadd213pd zmm7, zmm5, zmm27       # c6 + r2B*eB
    vfmadd213pd zmm8, zmm4, zmm26       # c5 + r2A*oA
    vfmadd213pd zmm9, zmm5, zmm26       # c5 + r2B*oB

    vfmadd213pd zmm6, zmm4, zmm25       # c4 + r2A*eA
    vfmadd213pd zmm7, zmm5, zmm25       # c4 + r2B*eB
    vfmadd213pd zmm8, zmm4, zmm24       # c3 + r2A*oA
    vfmadd213pd zmm9, zmm5, zmm24       # c3 + r2B*oB

    vfmadd213pd zmm6, zmm4, zmm23       # c2 + r2A*eA
    vfmadd213pd zmm7, zmm5, zmm23       # c2 + r2B*eB

    vfmadd231pd zmm6, zmm8, zmm0        # pA = eA + rA*oA
    vfmadd231pd zmm7, zmm9, zmm1        # pB = eB + rB*oB

    # FastTwoSum(1.0, r) -> s_hi + (s_lo + r2*p)
    vaddpd  zmm8, zmm22, zmm0           # s_hiA = 1.0 + rA
    vaddpd  zmm9, zmm22, zmm1           # s_hiB = 1.0 + rB
    vsubpd  zmm10, zmm22, zmm8          # 1.0 - s_hiA
    vsubpd  zmm11, zmm22, zmm9          # 1.0 - s_hiB
    vaddpd  zmm0, zmm10, zmm0           # s_loA
    vaddpd  zmm1, zmm11, zmm1           # s_loB
    vfmadd231pd zmm0, zmm4, zmm6        # s_loA + r2A*pA
    vfmadd231pd zmm1, zmm5, zmm7        # s_loB + r2B*pB
    vaddpd  zmm0, zmm8, zmm0            # polyA
    vaddpd  zmm1, zmm9, zmm1            # polyB
    vmulpd  zmm0, zmm0, zmm2            # outA
    vmulpd  zmm1, zmm1, zmm3            # outB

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
    lea     r10, [rip + .Lvec16_slow_ret]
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
    vpandq  zmm2, zmm0, zmm16
    vpcmpuq k1, zmm2, zmm17, 6
    kortestw k1, k1
    jnz     .Ltail

    vmovapd zmm2, zmm19
    vfmadd231pd zmm2, zmm0, zmm18
    vsubpd  zmm4, zmm2, zmm19
    vpsllq  zmm2, zmm2, 52

    vfnmadd231pd zmm0, zmm4, zmm20
    vfnmadd231pd zmm0, zmm4, zmm21
    vmulpd  zmm4, zmm0, zmm0

    vbroadcastsd zmm6, [rip + .Lc12]
    vbroadcastsd zmm8, [rip + .Lc11]
    vfmadd213pd zmm6, zmm4, zmm31
    vfmadd213pd zmm8, zmm4, zmm30
    vfmadd213pd zmm6, zmm4, zmm29
    vfmadd213pd zmm8, zmm4, zmm28
    vfmadd213pd zmm6, zmm4, zmm27
    vfmadd213pd zmm8, zmm4, zmm26
    vfmadd213pd zmm6, zmm4, zmm25
    vfmadd213pd zmm8, zmm4, zmm24
    vfmadd213pd zmm6, zmm4, zmm23

    vfmadd231pd zmm6, zmm8, zmm0
    vaddpd  zmm8, zmm22, zmm0           # s_hi
    vsubpd  zmm10, zmm22, zmm8          # 1.0 - s_hi
    vaddpd  zmm0, zmm10, zmm0           # s_lo
    vfmadd231pd zmm0, zmm4, zmm6
    vaddpd  zmm0, zmm8, zmm0
    vmulpd  zmm0, zmm0, zmm2

    vmovupd [rsi], zmm0
    add     rdi, 64
    add     rsi, 64
    sub     rdx, 8

.Ltail:
    test    rdx, rdx
    jz      .Ldone
.Ltail_loop:
    vmovsd  xmm0, [rdi]
    lea     r10, [rip + .Ltail_ret]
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

# ---------------------------------------------------------------------------
# Scalar fallback: xmm0 = x -> xmm0 = exp(x), returns via r10.
# Preserves rdi, rsi, rdx, r8, zmm16..zmm31.
# ---------------------------------------------------------------------------
.Lscalar:
    vmovq   rax, xmm0
    mov     rcx, rax
    movabs  r9, 0x7fffffffffffffff
    and     rcx, r9
    movabs  r11, 0x7ff0000000000000
    cmp     rcx, r11
    jae     .Lsc_inf_nan

    vucomisd xmm0, [rip + .Lover_lim]
    ja      .Lsc_overflow
    vucomisd xmm0, [rip + .Lunder_lim]
    jb      .Lsc_underflow

    vmulsd  xmm1, xmm0, [rip + .Linv_ln2]
    vroundsd xmm1, xmm1, xmm1, 8        # k (double), nearest even, no precision exc
    vcvttsd2si rax, xmm1                # k (int64, in [-1075, 1024])

    vfnmadd231sd xmm0, xmm1, [rip + .Lln2_hi]
    vfnmadd231sd xmm0, xmm1, [rip + .Lln2_lo]
    vmulsd  xmm2, xmm0, xmm0            # r2

    vmovsd  xmm3, [rip + .Lc12]
    vfmadd213sd xmm3, xmm0, [rip + .Lc11]
    vfmadd213sd xmm3, xmm0, [rip + .Lc10]
    vfmadd213sd xmm3, xmm0, [rip + .Lc9]
    vfmadd213sd xmm3, xmm0, [rip + .Lc8]
    vfmadd213sd xmm3, xmm0, [rip + .Lc7]
    vfmadd213sd xmm3, xmm0, [rip + .Lc6]
    vfmadd213sd xmm3, xmm0, [rip + .Lc5]
    vfmadd213sd xmm3, xmm0, [rip + .Lc4]
    vfmadd213sd xmm3, xmm0, [rip + .Lc3]
    vfmadd213sd xmm3, xmm0, [rip + .Lc2]

    vmovsd  xmm4, [rip + .Lone]
    vaddsd  xmm5, xmm4, xmm0            # s_hi
    vsubsd  xmm4, xmm4, xmm5            # 1.0 - s_hi
    vaddsd  xmm0, xmm4, xmm0            # s_lo
    vfmadd231sd xmm0, xmm2, xmm3
    vaddsd  xmm0, xmm5, xmm0

    mov     rcx, rax
    sar     rcx, 1                      # k1 = k >> 1
    sub     rax, rcx                    # k2 = k - k1
    add     rcx, 1023
    add     rax, 1023
    shl     rcx, 52
    shl     rax, 52
    vmovq   xmm1, rcx
    vmovq   xmm2, rax
    vmulsd  xmm0, xmm0, xmm1
    vmulsd  xmm0, xmm0, xmm2
    jmp     r10

.Lsc_overflow:
    vmovsd  xmm0, [rip + .Ldbl_max]
    vmulsd  xmm0, xmm0, xmm0
    jmp     r10

.Lsc_underflow:
    vmovsd  xmm0, [rip + .Ldbl_min]
    vmulsd  xmm0, xmm0, xmm0
    jmp     r10

.Lsc_inf_nan:
    ja      .Lsc_nan
    test    rax, rax
    js      .Lsc_neg_inf
    jmp     r10
.Lsc_neg_inf:
    vxorpd  xmm0, xmm0, xmm0
    jmp     r10
.Lsc_nan:
    vaddsd  xmm0, xmm0, xmm0
    jmp     r10

.size exp_inexact_f64, .-exp_inexact_f64

.section .rodata
.p2align 3
.Labs_mask:   .quad 0x7fffffffffffffff
.Lfast_max:   .quad 0x4086200000000000
.Linv_ln2:    .quad 0x3ff71547652b82fe
.Lmagic_bias: .quad 0x43380000000003ff
.Lln2_hi:     .quad 0x3fe62e42fefa3000
.Lln2_lo:     .quad 0x3d53de6af278ece6
.Lone:        .quad 0x3ff0000000000000
.Lc2:         .quad 0x3fe0000000000000
.Lc3:         .quad 0x3fc555555555555d
.Lc4:         .quad 0x3fa555555555555a
.Lc5:         .quad 0x3f81111111110326
.Lc6:         .quad 0x3f56c16c16c09b31
.Lc7:         .quad 0x3f2a01a01ac341d6
.Lc8:         .quad 0x3efa01a022d9af27
.Lc9:         .quad 0x3ec71ddfd4e9603d
.Lc10:        .quad 0x3e927e30d8f13aa1
.Lc11:        .quad 0x3e5af5ec83abb276
.Lc12:        .quad 0x3e2235e8a2aac2ab
.Lover_lim:   .quad 0x40862e42fefa39ef
.Lunder_lim:  .quad 0xc0874910d52d3052
.Ldbl_max:    .quad 0x7fefffffffffffff
.Ldbl_min:    .quad 0x0010000000000000

.section .note.GNU-stack,"",@progbits
