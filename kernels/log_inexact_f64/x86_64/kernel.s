.intel_syntax noprefix
# void log_inexact_f64(const double *x, double *out, size_t n);
#
# rdi = x, rsi = out, rdx = n. out[i] = log(x[i]) within 1 ULP.
#
# Clean-room table-free IEEE-754 double-precision natural logarithm.
# Out may alias x exactly.

.text
.globl log_inexact_f64
.type log_inexact_f64, @function
.p2align 4
log_inexact_f64:
    vbroadcastsd ymm15, [rip + .Lmin_normal]
    vbroadcastsd ymm14, [rip + .Ltwo]
    vbroadcastsd ymm13, [rip + .Lnorm_bias]
    vbroadcastsd ymm12, [rip + .Lmant_mask]
    vbroadcastsd ymm11, [rip + .Lsqrt2_half]
    vbroadcastsd ymm10, [rip + .Lone]

    cmp     rdx, 4
    jb      .Ltail

.p2align 4
.Lvec4:
    vmovupd ymm0, [rdi]                 # x

    # Normal positive check: (x - DBL_MIN) < (INF - DBL_MIN)
    # Using unsigned-via-sign-flip comparison: shift both by 2^63? Simpler:
    # Check x > 0 (sign bit 0) AND x >= DBL_MIN AND x < INF.
    vpxor    ymm2, ymm2, ymm2
    vpcmpgtq ymm3, ymm0, ymm15          # x > DBL_MIN (signed; false for neg/sub/0)
    vpcmpeqq ymm4, ymm0, ymm15          # x == DBL_MIN
    vpor     ymm3, ymm3, ymm4           # x >= DBL_MIN
    vpcmpgtq ymm4, ymm0, [rip + .Linf_m1] # x >= INF (or NaN signed? NaN with sign 0 > INF_m1; neg caught by ymm3!)
    vandnpd  ymm3, ymm4, ymm3           # normal positive
    # Also invert to test if any lane is bad
    vpxor    ymm4, ymm4, ymm4
    vpcmpeqq ymm4, ymm4, ymm4           # all 1s
    vpxor    ymm3, ymm3, ymm4           # bad lanes
    vptest   ymm3, ymm3
    jnz      .Lvec4_slow

    # Normalize x = 2^k * m, m in [sqrt(2)/2, sqrt(2)].
    vpaddq   ymm2, ymm0, ymm13          # biased
    vpsrlq   ymm3, ymm2, 52
    vpsubq   ymm3, ymm3, [rip + .Lbias] # k (int64 in [ -1022, 1024 ])
    # Convert 4x int64 k to double via vcvtdq2pd on extracted low 32-bit signed lanes.
    vextracti128 xmm5, ymm3, 1
    vshufps  xmm4, xmm3, xmm5, 0x88     # [k0, k1, k2, k3] as int32
    vcvtdq2pd ymm3, xmm4                # k (double)

    vpand    ymm2, ymm2, ymm12
    vpaddq   ymm2, ymm2, ymm11          # m

    vsubpd   ymm0, ymm2, ymm10          # f = m - 1.0
    vaddpd   ymm2, ymm14, ymm0          # s_hi = 2.0 + f
    vsubpd   ymm6, ymm14, ymm2
    vaddpd   ymm6, ymm6, ymm0           # s_lo = (2.0 - s_hi) + f
    vdivpd   ymm4, ymm10, ymm2          # inv_s = 1.0 / s_hi
    vmulpd   ymm5, ymm0, ymm4           # u = f * inv_s
    vfnmadd231pd ymm0, ymm5, ymm2       # f - u*s_hi
    vfnmadd231pd ymm0, ymm5, ymm6       # - u*s_lo
    vmulpd   ymm0, ymm0, ymm4           # u_lo

    vmulpd   ymm2, ymm5, ymm5           # t = u^2
    vmulpd   ymm4, ymm2, ymm2           # t2 = t^2

    # 2-way Horner for P(t)
    vbroadcastsd ymm6, [rip + .Lc8]
    vbroadcastsd ymm7, [rip + .Lc9]
    vbroadcastsd ymm8, [rip + .Lc6]
    vbroadcastsd ymm9, [rip + .Lc7]
    vfmadd213pd  ymm6, ymm4, ymm8
    vfmadd213pd  ymm7, ymm4, ymm9
    vbroadcastsd ymm8, [rip + .Lc4]
    vbroadcastsd ymm9, [rip + .Lc5]
    vfmadd213pd  ymm6, ymm4, ymm8
    vfmadd213pd  ymm7, ymm4, ymm9
    vbroadcastsd ymm8, [rip + .Lc2]
    vbroadcastsd ymm9, [rip + .Lc3]
    vfmadd213pd  ymm6, ymm4, ymm8
    vfmadd213pd  ymm7, ymm4, ymm9
    vbroadcastsd ymm8, [rip + .Lc0]
    vbroadcastsd ymm9, [rip + .Lc1]
    vfmadd213pd  ymm6, ymm4, ymm8
    vfmadd213pd  ymm7, ymm4, ymm9
    vfmadd213pd  ymm7, ymm2, ymm6       # P(t)

    vaddpd   ymm5, ymm5, ymm5           # w = 2*u
    vaddpd   ymm0, ymm0, ymm0           # w_lo = 2*u_lo
    vmulpd   ymm2, ymm5, ymm2           # w*t
    vfmadd231pd ymm0, ymm2, ymm7        # poly

    # Reconstruct: FastTwoSum(k*LN2_HI, w) + (poly + k*LN2_LO)
    vbroadcastsd ymm8, [rip + .Lln2_hi]
    vbroadcastsd ymm9, [rip + .Lln2_lo]
    vmulpd   ymm2, ymm3, ymm8           # hi
    vmulpd   ymm3, ymm3, ymm9           # lo_k
    vaddpd   ymm4, ymm2, ymm5           # sh
    vsubpd   ymm2, ymm2, ymm4           # hi - sh
    vaddpd   ymm2, ymm2, ymm5           # sl
    vaddpd   ymm0, ymm0, ymm3           # poly + lo_k
    vaddpd   ymm0, ymm2, ymm0           # sl + poly + lo_k
    vaddpd   ymm0, ymm4, ymm0

    vmovupd  [rsi], ymm0
    add      rdi, 32
    add      rsi, 32
    sub      rdx, 4
    cmp      rdx, 4
    jae      .Lvec4
    jmp      .Ltail

.Lvec4_slow:
    mov     r8d, 4
.Lvec4_slow_loop:
    vmovsd  xmm0, [rdi]
    lea     r11, [rip + .Lvec4_slow_ret]
    jmp     .Lscalar
.Lvec4_slow_ret:
    vmovsd  [rsi], xmm0
    add     rdi, 8
    add     rsi, 8
    dec     r8d
    jnz     .Lvec4_slow_loop
    sub     rdx, 4
    cmp     rdx, 4
    jae     .Lvec4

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

# Scalar fallback: xmm0 = x, returns in xmm0, jumps to r11.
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
    vsubsd  xmm0, xmm2, xmm9            # f
    vaddsd  xmm2, xmm14, xmm0           # s_hi
    vsubsd  xmm6, xmm14, xmm2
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

.section .rodata
.p2align 5
.Linf_m1:
    .quad 0x7fefffffffffffff, 0x7fefffffffffffff, 0x7fefffffffffffff, 0x7fefffffffffffff
.Lbias:
    .quad 1023, 1023, 1023, 1023
.Lmin_normal: .quad 0x0010000000000000
.Lrange_span: .quad 0x7fe0000000000000
.Lnorm_bias:  .quad 0x00095f619980c433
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
