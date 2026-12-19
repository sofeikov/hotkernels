.intel_syntax noprefix
# void log1p_inexact_f64(const double *x, double *out, size_t n);
#
# rdi = x, rsi = out, rdx = n. out[i] = log1p(x[i]) within 1 ULP.
# Out may alias x exactly.

.text
.globl log1p_inexact_f64
.type log1p_inexact_f64, @function
.p2align 4
log1p_inexact_f64:
    vbroadcastsd ymm15, [rip + .Labs_mask]
    vbroadcastsd ymm14, [rip + .Lmin_normal]
    vbroadcastsd ymm13, [rip + .Lquarter]
    vbroadcastsd ymm12, [rip + .Ltwo]
    vbroadcastsd ymm11, [rip + .Lone]

    cmp     rdx, 4
    jb      .Ltail

.p2align 4
.Lvec4:
    vmovupd ymm0, [rdi]                 # x

    # Domain check: DBL_MIN <= |x| <= 0.25
    vandpd   ymm2, ymm0, ymm15          # |x|
    vpcmpgtq ymm3, ymm14, ymm2          # |x| < DBL_MIN
    vpcmpgtq ymm4, ymm2, ymm13          # |x| > 0.25 (incl inf, NaN)
    vpor     ymm3, ymm3, ymm4
    vptest   ymm3, ymm3
    jnz      .Lvec4_gen_chk

    # FastTwoSum(2.0, x) -> (s_hi, s_lo)
    vaddpd   ymm2, ymm12, ymm0          # s_hi
    vsubpd   ymm3, ymm12, ymm2          # 2 - s_hi
    vaddpd   ymm3, ymm3, ymm0           # s_lo
    vdivpd   ymm4, ymm11, ymm2          # inv_s
    vmulpd   ymm5, ymm0, ymm4           # u
    vfnmadd231pd ymm0, ymm5, ymm2       # x - u*s_hi
    vfnmadd231pd ymm0, ymm5, ymm3       # - u*s_lo
    vmulpd   ymm0, ymm0, ymm4           # u_lo

    vmulpd   ymm2, ymm5, ymm5           # t = u^2
    vmulpd   ymm4, ymm2, ymm2           # t2 = t^2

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
    vfmadd213pd  ymm7, ymm2, ymm6

    vaddpd   ymm5, ymm5, ymm5           # w
    vaddpd   ymm0, ymm0, ymm0           # w_lo
    vmulpd   ymm2, ymm5, ymm2           # w*t
    vfmadd231pd ymm0, ymm2, ymm7
    vaddpd   ymm0, ymm5, ymm0

    vmovupd  [rsi], ymm0
    add      rdi, 32
    add      rsi, 32
    sub      rdx, 4
    cmp      rdx, 4
    jae      .Lvec4
    jmp      .Ltail

.Lvec4_gen_chk:
    # General vector fast path: all 4 lanes in [-0.999999, -2^-45] U [2^-45, 2^53)
    vbroadcastsd ymm4, [rip + .Lgen_min]
    vpcmpgtq ymm3, ymm4, ymm2           # |x| < 2^-45
    vbroadcastsd ymm4, [rip + .Lneg_max]
    vbroadcastsd ymm5, [rip + .Lpos_max]
    vblendvpd ymm4, ymm5, ymm4, ymm0    # sign ? 0.999999 : (2^53 - 1)
    vpcmpgtq ymm4, ymm2, ymm4           # |x| > limit
    vpor     ymm3, ymm3, ymm4
    vptest   ymm3, ymm3
    jnz      .Lvec4_slow

    # Exact Knuth TwoSum(1.0, x) -> (y, c), corr = c / y
    vaddpd   ymm2, ymm11, ymm0          # y
    vsubpd   ymm3, ymm2, ymm11          # v = y - 1
    vsubpd   ymm4, ymm2, ymm3           # y - v
    vsubpd   ymm4, ymm11, ymm4          # 1 - (y - v)
    vsubpd   ymm0, ymm0, ymm3           # x - v
    vaddpd   ymm0, ymm4, ymm0           # c
    vdivpd   ymm10, ymm0, ymm2          # corr (in ymm10)

    # Normalize y = 2^k * m, m in [sqrt(2)/2, sqrt(2)]
    vpaddq   ymm2, ymm2, [rip + .Lnorm_bias_v]
    vpsrlq   ymm3, ymm2, 52
    vpsubq   ymm3, ymm3, [rip + .Lbias_v]
    vextracti128 xmm5, ymm3, 1
    vshufps  xmm4, xmm3, xmm5, 0x88
    vcvtdq2pd ymm3, xmm4                # k (double)
    vpand    ymm2, ymm2, [rip + .Lmant_mask_v]
    vpaddq   ymm2, ymm2, [rip + .Lsqrt2_half_v] # m

    # f = m - 1, exact FastTwoSum(2.0, f) -> (s_hi, s_lo)
    vsubpd   ymm0, ymm2, ymm11          # f
    vaddpd   ymm2, ymm12, ymm0          # s_hi
    vsubpd   ymm6, ymm12, ymm2
    vaddpd   ymm6, ymm6, ymm0           # s_lo
    vdivpd   ymm4, ymm11, ymm2          # inv_s
    vmulpd   ymm5, ymm0, ymm4           # u
    vfnmadd231pd ymm0, ymm5, ymm2
    vfnmadd231pd ymm0, ymm5, ymm6
    vmulpd   ymm0, ymm0, ymm4           # u_lo
    vmulpd   ymm2, ymm5, ymm5           # t
    vmulpd   ymm4, ymm2, ymm2           # t2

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
    vfmadd213pd  ymm7, ymm2, ymm6

    vaddpd   ymm5, ymm5, ymm5           # w
    vaddpd   ymm0, ymm0, ymm0           # w_lo
    vmulpd   ymm2, ymm5, ymm2
    vfmadd231pd ymm0, ymm2, ymm7        # poly
    vaddpd   ymm0, ymm0, ymm10          # poly + corr

    vbroadcastsd ymm8, [rip + .Lln2_hi]
    vbroadcastsd ymm9, [rip + .Lln2_lo]
    vmulpd   ymm2, ymm3, ymm8           # hi
    vmulpd   ymm3, ymm3, ymm9           # lo_k
    vaddpd   ymm4, ymm2, ymm5           # sh
    vsubpd   ymm2, ymm2, ymm4
    vaddpd   ymm2, ymm2, ymm5           # sl
    vaddpd   ymm0, ymm0, ymm3
    vaddpd   ymm0, ymm2, ymm0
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
    movabs  r10, 0x7fffffffffffffff
    mov     rcx, rax
    and     rcx, r10
    movabs  r10, 0x7ff0000000000000
    cmp     rcx, r10
    ja      .Ls_nan
    test    rcx, rcx
    jz      .Ls_ret
    movabs  r10, 0x0010000000000000
    cmp     rcx, r10
    jb      .Ls_subnormal
    movabs  r10, 0xbff0000000000000
    cmp     rax, r10
    je      .Ls_divzero
    test    rax, rax
    jns     .Ls_chk_inf
    movabs  r10, 0x3ff0000000000000
    cmp     rcx, r10
    ja      .Ls_invalid
    jmp     .Ls_finite
.Ls_chk_inf:
    movabs  r10, 0x7ff0000000000000
    cmp     rax, r10
    je      .Ls_ret

.Ls_finite:
    vcomisd xmm0, [rip + .Lsmall_lo]
    jbe     .Ls_general
    vcomisd xmm0, [rip + .Lsmall_hi]
    jae     .Ls_general

    # FastTwoSum(2.0, x)
    vaddsd  xmm2, xmm12, xmm0
    vsubsd  xmm3, xmm12, xmm2
    vaddsd  xmm3, xmm3, xmm0
    vdivsd  xmm4, xmm11, xmm2
    vmulsd  xmm5, xmm0, xmm4
    vfnmadd231sd xmm0, xmm5, xmm2
    vfnmadd231sd xmm0, xmm5, xmm3
    vmulsd  xmm0, xmm0, xmm4
    vmulsd  xmm2, xmm5, xmm5
    vmulsd  xmm4, xmm2, xmm2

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
    vaddsd  xmm0, xmm5, xmm0
    jmp     r11

.Ls_general:
    movabs  r10, 0x4340000000000000     # 2^53
    cmp     rcx, r10
    jae     .Ls_huge
    vaddsd  xmm1, xmm11, xmm0           # y = 1.0 + x
    vsubsd  xmm2, xmm1, xmm11           # v = y - 1.0
    vsubsd  xmm3, xmm1, xmm2
    vsubsd  xmm3, xmm11, xmm3           # 1.0 - (y - v)
    vsubsd  xmm4, xmm0, xmm2            # x - v
    vaddsd  xmm3, xmm3, xmm4            # c
    vdivsd  xmm10, xmm3, xmm1           # corr = c / y
    jmp     .Ls_do_log
.Ls_huge:
    vmovapd xmm1, xmm0
    vxorpd  xmm10, xmm10, xmm10

.Ls_do_log:
    vmovq   rax, xmm1
    movabs  r10, 0x00095f619980c433
    add     rax, r10
    mov     rcx, rax
    sar     rcx, 52
    sub     rcx, 1023
    vcvtsi2sd xmm3, xmm3, rcx           # k
    movabs  r10, 0x000fffffffffffff
    and     rax, r10
    movabs  r10, 0x3fe6a09e667f3bcd
    add     rax, r10
    vmovq   xmm2, rax                   # m

    vsubsd  xmm0, xmm2, xmm11           # f
    vaddsd  xmm2, xmm12, xmm0           # s_hi
    vsubsd  xmm6, xmm12, xmm2
    vaddsd  xmm6, xmm6, xmm0            # s_lo
    vdivsd  xmm4, xmm11, xmm2           # inv_s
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
    vaddsd  xmm0, xmm0, xmm10           # poly + corr

    vmulsd  xmm2, xmm3, [rip + .Lln2_hi]
    vmulsd  xmm3, xmm3, [rip + .Lln2_lo]
    vaddsd  xmm4, xmm2, xmm5
    vsubsd  xmm2, xmm2, xmm4
    vaddsd  xmm2, xmm2, xmm5
    vaddsd  xmm0, xmm0, xmm3
    vaddsd  xmm0, xmm2, xmm0
    vaddsd  xmm0, xmm4, xmm0
    jmp     r11

.Ls_subnormal:
    vmulsd  xmm1, xmm0, xmm0            # raises FE_UNDERFLOW
    jmp     r11

.Ls_divzero:
    vmovsd  xmm0, [rip + .Lneg_one]
    vxorpd  xmm1, xmm1, xmm1
    vdivsd  xmm0, xmm0, xmm1
    jmp     r11

.Ls_invalid:
    vxorpd  xmm0, xmm0, xmm0
    vdivsd  xmm0, xmm0, xmm0
    jmp     r11

.Ls_nan:
    vaddsd  xmm0, xmm0, xmm0
.Ls_ret:
    jmp     r11

.section .rodata
.p2align 5
.Lnorm_bias_v:  .quad 0x00095f619980c433, 0x00095f619980c433, 0x00095f619980c433, 0x00095f619980c433
.Lbias_v:       .quad 1023, 1023, 1023, 1023
.Lmant_mask_v:  .quad 0x000fffffffffffff, 0x000fffffffffffff, 0x000fffffffffffff, 0x000fffffffffffff
.Lsqrt2_half_v: .quad 0x3fe6a09e667f3bcd, 0x3fe6a09e667f3bcd, 0x3fe6a09e667f3bcd, 0x3fe6a09e667f3bcd
.Lgen_min:      .quad 0x3d20000000000000
.Lneg_max:      .quad 0x3fefffbe76c8b439
.Lpos_max:      .quad 0x433fffffffffffff
.Labs_mask:   .quad 0x7fffffffffffffff
.Lmin_normal: .quad 0x0010000000000000
.Lquarter:    .quad 0x3fd0000000000000
.Lsmall_hi:   .quad 0x3fda827999fcef32
.Lsmall_lo:   .quad 0xbfd2bec333018867
.Ltwo:        .quad 0x4000000000000000
.Lone:        .quad 0x3ff0000000000000
.Lneg_one:    .quad 0xbff0000000000000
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
