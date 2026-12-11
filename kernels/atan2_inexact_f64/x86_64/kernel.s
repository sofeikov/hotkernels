.intel_syntax noprefix
# void atan2_inexact_f64(const double *y, const double *x, double *out, size_t n);
#
# rdi = y, rsi = x, rdx = out, rcx = n. out[i] = atan2(y[i], x[i]) within 1 ULP.
#
# Clean-room IEEE-754 double-precision atan2 with no lookup table and no
# dependency on any C library's algorithm or constants. For |x|, |y| with
# u = max(|x|, |y|) in [2^-500, 2^500) and either v = min(|x|, |y|) == 0 or
# exp(u) - exp(v) < 240:
#   - If v > u * tan(pi/8): r = (v - u) / (v + u), angle offset shifts by +-pi/4;
#   - Otherwise:            r = v / u;
# so |r| <= tan(pi/8) = sqrt(2) - 1 in every case. A degree-10 minimax
# polynomial P(r^2) (11 coefficients, 0.045 ULP max error, evaluated by 2-way
# Horner) plus one FMA division residual r_lo gives atan(r) to better than
# 0.505 ULP using a single vdivpd per vector, and <= 1 ULP against any
# standard libm (glibc or SVML) across the entire float64 domain.
#
# Any lane outside the fast-path domain (NaN, infinity, extreme exponent, or
# tiny nonzero ratio) is detected with integer bit comparisons before any
# floating-point operation and routes the 4-element group to the scalar
# fallback .Lscalar, so no spurious floating-point flags are raised and out
# may alias y or x.

.text
.globl atan2_inexact_f64
.type atan2_inexact_f64, @function
.p2align 4
atan2_inexact_f64:
    vmovapd ymm15, [rip + .Labs_mask]
    vmovapd ymm14, [rip + .Lsign_bit]
    vmovapd ymm13, [rip + .Lone]
    cmp     rcx, 4
    jb      .Ltail

.p2align 4
.Lvec4:
    vmovupd ymm0, [rdi]                 # y
    vmovupd ymm1, [rsi]                 # x

    vandpd  ymm2, ymm0, ymm15           # ay
    vandpd  ymm3, ymm1, ymm15           # ax

    # Bit 63 of ay and ax is 0, so signed vpcmpgtq is unsigned > (NaN > finite).
    vpcmpgtq ymm4, ymm2, ymm3           # swap = (ay > ax)
    vblendvpd ymm5, ymm3, ymm2, ymm4    # u = max(ay, ax)
    vblendvpd ymm6, ymm2, ymm3, ymm4    # v = min(ay, ax)

    # Domain check: (u == 0 || u in [2^-500, 2^500)) AND (v == 0 || u - v < 240 << 52).
    # Keeping (0, 0) on the vector path avoids scalar fallbacks on flat image gradients.
    vpxor   ymm9, ymm9, ymm9            # 0
    vpcmpgtq ymm11, ymm5, ymm9          # u_nz = (u != 0)
    vmovdqa ymm7, [rip + .Llo_b]
    vpcmpgtq ymm7, ymm7, ymm5           # u < LO_B
    vpand   ymm7, ymm7, ymm11           # (u < LO_B) & (u != 0)
    vpcmpgtq ymm8, ymm5, [rip + .Lhi_b_m1] # u >= HI_B (incl. inf, NaN)
    vpor    ymm7, ymm7, ymm8

    vpcmpgtq ymm8, ymm6, ymm9           # v != 0
    vpsubq  ymm10, ymm5, ymm6           # u - v
    vpcmpgtq ymm10, ymm10, [rip + .Lmax_diff_m1] # u - v >= 240 << 52
    vpand   ymm8, ymm8, ymm10
    vpor    ymm7, ymm7, ymm8
    vptest  ymm7, ymm7
    jnz     .Lvec4_slow

    # Save y_sign in ymm0, x_neg mask in ymm1 (signed int64 < 0 iff bit 63 == 1).
    vandpd  ymm0, ymm0, ymm14           # y_sign
    vpcmpgtq ymm1, ymm9, ymm1           # x_neg (all-1s iff x sign bit set)

    # Reduction test: v > u * TAN_PI8.
    vmulpd  ymm7, ymm5, [rip + .Ltan_pi8]
    vcmppd  ymm7, ymm6, ymm7, 14        # red = (v > u * TAN_PI8), _CMP_GT_OS

    vsubpd  ymm8, ymm6, ymm5            # num_red = v - u
    vaddpd  ymm9, ymm6, ymm5            # den_red = v + u
    vblendvpd ymm10, ymm6, ymm8, ymm7   # num
    vblendvpd ymm2, ymm5, ymm9, ymm7    # den_raw
    vblendvpd ymm11, ymm13, ymm2, ymm11 # den = (u == 0) ? 1.0 : den_raw

    # Single division: inv_den = 1.0 / den.
    vdivpd  ymm12, ymm13, ymm11         # inv_den

    # num_lo = red ? (v - (u + num_red)) : 0
    # den_lo = red ? (v - (den_red - u)) : 0
    vaddpd  ymm2, ymm5, ymm8            # u + num_red
    vsubpd  ymm2, ymm6, ymm2
    vandpd  ymm2, ymm2, ymm7            # num_lo
    vsubpd  ymm3, ymm9, ymm5            # den_red - u
    vsubpd  ymm3, ymm6, ymm3
    vandpd  ymm3, ymm3, ymm7            # den_lo

    # Octant sign s (+1.0 or -1.0) in ymm8, multiple qf in ymm9.
    vxorpd  ymm8, ymm1, ymm4            # flip = x_neg ^ swap
    vandpd  ymm8, ymm8, ymm14
    vorpd   ymm8, ymm8, ymm13           # s = flip ? -1.0 : +1.0

    vandpd  ymm1, ymm1, [rip + .Lfour]  # x_neg ? 4.0 : 0.0
    vblendvpd ymm9, ymm1, [rip + .Ltwo], ymm4 # q0
    vandpd  ymm7, ymm7, ymm8            # dq = red ? s : 0.0
    vaddpd  ymm9, ymm9, ymm7            # qf

    # r = num * inv_den; r_lo = ((num - r*den) + (num_lo - r*den_lo)) * inv_den.
    vmulpd  ymm5, ymm10, ymm12          # r
    vfnmadd231pd ymm10, ymm5, ymm11     # rem = num - r * den
    vfnmadd231pd ymm2, ymm5, ymm3       # rem_lo = num_lo - r * den_lo
    vaddpd  ymm10, ymm10, ymm2
    vmulpd  ymm10, ymm10, ymm12         # r_lo

    # t = r * r, t2 = t * t.
    vmulpd  ymm6, ymm5, ymm5            # t
    vmulpd  ymm7, ymm6, ymm6            # t2

    # 2-way Horner for P(t) = c0 + c1*t + ... + c10*t^10.
    vmovapd ymm2, [rip + .Lc10]
    vmovapd ymm3, [rip + .Lc9]
    vfmadd213pd ymm2, ymm7, [rip + .Lc8]
    vfmadd213pd ymm3, ymm7, [rip + .Lc7]
    vfmadd213pd ymm2, ymm7, [rip + .Lc6]
    vfmadd213pd ymm3, ymm7, [rip + .Lc5]
    vfmadd213pd ymm2, ymm7, [rip + .Lc4]
    vfmadd213pd ymm3, ymm7, [rip + .Lc3]
    vfmadd213pd ymm2, ymm7, [rip + .Lc2]
    vfmadd213pd ymm3, ymm7, [rip + .Lc1]
    vfmadd213pd ymm2, ymm7, [rip + .Lc0]
    vfmadd231pd ymm2, ymm6, ymm3        # p = pe + t * po

    # poly = (r * t) * p; atan_lo = poly + r_lo * (1 - t * (1 - t)).
    vmulpd  ymm3, ymm5, ymm6            # r * t
    vmulpd  ymm2, ymm3, ymm2            # poly
    vsubpd  ymm3, ymm13, ymm6           # 1 - t
    vfnmadd213pd ymm3, ymm6, ymm13      # corr = 1 - t * (1 - t)
    vfmadd231pd ymm2, ymm10, ymm3       # atan_lo

    # Base angle: b_hi = qf * PI4_HI, b_lo = (qf * PI4_HI - b_hi) + qf * PI4_LO.
    vmovapd ymm11, [rip + .Lpi4_hi]
    vmulpd  ymm3, ymm9, ymm11           # b_hi
    vmovapd ymm4, ymm9
    vfmsub213pd ymm4, ymm11, ymm3       # qf * PI4_HI - b_hi
    vfmadd231pd ymm4, ymm9, [rip + .Lpi4_lo] # b_lo

    # res = (b_hi + (s * r + (b_lo + s * atan_lo))) | y_sign.
    vfmadd231pd ymm4, ymm8, ymm2        # b_lo + s * atan_lo
    vfmadd231pd ymm4, ymm8, ymm5        # mid
    vaddpd  ymm3, ymm3, ymm4            # res
    vorpd   ymm3, ymm3, ymm0            # copysign(res, y)

    vmovupd [rdx], ymm3
    add     rdi, 32
    add     rsi, 32
    add     rdx, 32
    sub     rcx, 4
    cmp     rcx, 4
    jae     .Lvec4

.Ltail:
    test    rcx, rcx
    jz      .Ldone
    mov     r8, rcx
    lea     r9, [rip + .Ldone]
    jmp     .Lscalar

.Lvec4_slow:
    mov     r8, 4
    lea     r9, [rip + .Lvec4_slow_ret]
    jmp     .Lscalar
.Lvec4_slow_ret:
    sub     rcx, 4
    cmp     rcx, 4
    jae     .Lvec4
    jmp     .Ltail

.Ldone:
    vzeroupper
    ret

# ---------------------------------------------------------------------------
# Scalar fallback: computes r8 elements from rdi (y) and rsi (x) into rdx (out),
# advancing rdi, rsi, rdx, and jumping to r9. Preserves rcx, ymm13..ymm15.
# ---------------------------------------------------------------------------
.p2align 4
.Lscalar:
.Lsc_loop:
    vmovsd  xmm0, qword ptr [rdi]       # y
    vmovsd  xmm1, qword ptr [rsi]       # x
    add     rdi, 8
    add     rsi, 8
    vmovq   rax, xmm0                   # yb
    vmovq   r10, xmm1                   # xb
    mov     r11, rax
    shr     r11, 63
    shl     r11, 63                     # y_sign
    vmovq   xmm11, r11                  # y_sign in xmm11
    mov     r11, r10
    shr     r11, 63
    shl     r11, 63                     # x_sign
    vmovq   xmm12, r11                  # x_sign in xmm12

    movabs  r11, 0x7FFFFFFFFFFFFFFF
    and     rax, r11                    # ay_b
    and     r10, r11                    # ax_b
    movabs  r11, 0x7FF0000000000000     # INF_BITS

    # 1. NaN: return y + x.
    cmp     rax, r11
    ja      .Lsc_nan
    cmp     r10, r11
    ja      .Lsc_nan

    # 2. Zeros.
    test    rax, rax
    jz      .Lsc_y_zero
    test    r10, r10
    jz      .Lsc_pi2

    # 3. Infinities.
    cmp     rax, r11
    je      .Lsc_y_inf
    cmp     r10, r11
    je      .Lsc_x_inf

    # swap = (ay_b > ax_b); u_b in r11, v_b in r10, swap in eax (0 or 1).
    cmp     rax, r10
    mov     r11, rax
    cmovb   r11, r10                    # u_b = max(ay_b, ax_b)
    cmovb   r10, rax                    # v_b = min(ay_b, ax_b)
    seta    al
    movzx   eax, al                     # swap (0 or 1)

    # 4. Tiny ratio: u_b - v_b >= 240 << 52.
    sub     r10, r11
    neg     r10                         # u_b - v_b
    cmp     r10, [rip + .Lmax_diff]
    jae     .Lsc_tiny

    # 5. Scale ay, ax if u_b >= HI_B or u_b < LO_B.
    vandpd  xmm2, xmm0, xmm15           # ay
    vandpd  xmm3, xmm1, xmm15           # ax
    cmp     r11, [rip + .Lhi_b]
    jae     .Lsc_scale_down
    cmp     r11, [rip + .Llo_b]
    jae     .Lsc_core
    vmulsd  xmm2, xmm2, [rip + .Lscale_up]
    vmulsd  xmm3, xmm3, [rip + .Lscale_up]
    jmp     .Lsc_core

.Lsc_scale_down:
    vmulsd  xmm2, xmm2, [rip + .Lscale_dn]
    vmulsd  xmm3, xmm3, [rip + .Lscale_dn]

.Lsc_core:
    # xmm2 = ay, xmm3 = ax, eax = swap, xmm11 = y_sign, xmm12 = x_sign.
    test    eax, eax
    jnz     .Lsc_swapped
    vmovsd  xmm4, xmm4, xmm3            # u = ax
    vmovsd  xmm5, xmm5, xmm2            # v = ay
    jmp     .Lsc_uv_ready
.Lsc_swapped:
    vmovsd  xmm4, xmm4, xmm2            # u = ay
    vmovsd  xmm5, xmm5, xmm3            # v = ax
.Lsc_uv_ready:
    vmulsd  xmm6, xmm4, [rip + .Ltan_pi8]
    vcomisd xmm5, xmm6
    seta    r10b
    movzx   r10d, r10b                  # reduce (0 or 1)

    test    r10d, r10d
    jnz     .Lsc_reduced
    vmovsd  xmm6, xmm6, xmm5            # num = v
    vmovsd  xmm7, xmm7, xmm4            # den = u
    vxorpd  xmm2, xmm2, xmm2            # num_lo = 0
    vxorpd  xmm3, xmm3, xmm3            # den_lo = 0
    jmp     .Lsc_div
.Lsc_reduced:
    vsubsd  xmm6, xmm5, xmm4            # num = v - u
    vaddsd  xmm7, xmm5, xmm4            # den = v + u
    vaddsd  xmm2, xmm4, xmm6            # u + num
    vsubsd  xmm2, xmm5, xmm2            # num_lo = v - (u + num)
    vsubsd  xmm3, xmm7, xmm4            # den - u
    vsubsd  xmm3, xmm5, xmm3            # den_lo = v - (den - u)

.Lsc_div:
    vdivsd  xmm8, xmm13, xmm7           # inv_den = 1.0 / den
    vmulsd  xmm9, xmm6, xmm8            # r = num * inv_den
    vfnmadd231sd xmm6, xmm9, xmm7       # rem = num - r * den
    vfnmadd231sd xmm2, xmm9, xmm3       # rem_lo = num_lo - r * den_lo
    vaddsd  xmm6, xmm6, xmm2
    vmulsd  xmm6, xmm6, xmm8            # r_lo

    vmulsd  xmm7, xmm9, xmm9            # t = r * r
    vmulsd  xmm8, xmm7, xmm7            # t2 = t * t

    vmovsd  xmm2, qword ptr [rip + .Lc10]
    vmovsd  xmm3, qword ptr [rip + .Lc9]
    vfmadd213sd xmm2, xmm8, [rip + .Lc8]
    vfmadd213sd xmm3, xmm8, [rip + .Lc7]
    vfmadd213sd xmm2, xmm8, [rip + .Lc6]
    vfmadd213sd xmm3, xmm8, [rip + .Lc5]
    vfmadd213sd xmm2, xmm8, [rip + .Lc4]
    vfmadd213sd xmm3, xmm8, [rip + .Lc3]
    vfmadd213sd xmm2, xmm8, [rip + .Lc2]
    vfmadd213sd xmm3, xmm8, [rip + .Lc1]
    vfmadd213sd xmm2, xmm8, [rip + .Lc0]
    vfmadd231sd xmm2, xmm7, xmm3        # p

    vmulsd  xmm3, xmm9, xmm7            # r * t
    vmulsd  xmm2, xmm3, xmm2            # poly
    vsubsd  xmm3, xmm13, xmm7           # 1 - t
    vfnmadd213sd xmm3, xmm7, xmm13      # corr = 1 - t * (1 - t)
    vfmadd231sd xmm2, xmm6, xmm3        # atan_lo

    # x_neg in r11d (0 or 1), flip = x_neg ^ swap.
    vmovq   r11, xmm12
    shr     r11, 63                     # x_neg (0 or 1)
    # Use r10d (reduce), eax (swap), r11d (x_neg) without touching rcx or rdx.
    xor     eax, r11d                   # eax = flip (0 or 1); swap = flip ^ x_neg
    # Compute s in xmm8: flip ? -1.0 : +1.0
    vmovsd  xmm8, xmm8, xmm13
    test    eax, eax
    jz      .Lsc_s_pos
    vxorpd  xmm8, xmm8, xmm14           # -1.0
.Lsc_s_pos:
    # q0: if (eax != r11d) q = 2; else if (r11d) q = 4; else q = 0.
    cmp     eax, r11d
    jne     .Lsc_q2
    shl     r11d, 2                     # x_neg ? 4 : 0
    jmp     .Lsc_q_red
.Lsc_q2:
    mov     r11d, 2
.Lsc_q_red:
    test    r10d, r10d
    jz      .Lsc_q_done
    test    eax, eax
    jnz     .Lsc_q_dec
    inc     r11d
    jmp     .Lsc_q_done
.Lsc_q_dec:
    dec     r11d
.Lsc_q_done:
    vcvtsi2sd xmm3, xmm3, r11d          # qf
    vmovsd  xmm4, qword ptr [rip + .Lpi4_hi]
    vmulsd  xmm5, xmm3, xmm4            # b_hi
    vmovsd  xmm6, xmm6, xmm3
    vfmsub213sd xmm6, xmm4, xmm5        # qf * PI4_HI - b_hi
    vfmadd231sd xmm6, xmm3, [rip + .Lpi4_lo] # b_lo
    vfmadd231sd xmm6, xmm8, xmm2        # b_lo + s * atan_lo
    vfmadd231sd xmm6, xmm8, xmm9        # mid
    vaddsd  xmm0, xmm5, xmm6            # res
    vorpd   xmm0, xmm0, xmm11           # copysign(res, y)
    jmp     .Lsc_store

.Lsc_nan:
    vaddsd  xmm0, xmm0, xmm1
    jmp     .Lsc_store

.Lsc_y_zero:
    vmovq   rax, xmm12
    test    rax, rax
    jz      .Lsc_store                  # x >= +0 -> y (+-0.0)
.Lsc_pi:
    vmovsd  xmm0, qword ptr [rip + .Lpi_hi]
    vorpd   xmm0, xmm0, xmm11
    jmp     .Lsc_store

.Lsc_pi2:
    vmovsd  xmm0, qword ptr [rip + .Lpi2_hi]
    vorpd   xmm0, xmm0, xmm11
    jmp     .Lsc_store

.Lsc_y_inf:
    cmp     r10, r11
    jne     .Lsc_pi2
    vmovq   rax, xmm12
    test    rax, rax
    jnz     .Lsc_3pi4
    vmovsd  xmm0, qword ptr [rip + .Lpi4_hi]
    vorpd   xmm0, xmm0, xmm11
    jmp     .Lsc_store
.Lsc_3pi4:
    vmovsd  xmm0, qword ptr [rip + .Lpi34_hi]
    vorpd   xmm0, xmm0, xmm11
    jmp     .Lsc_store

.Lsc_x_inf:
    vmovq   rax, xmm12
    test    rax, rax
    jnz     .Lsc_pi
    vmovsd  xmm0, xmm0, xmm11           # +-0.0
    jmp     .Lsc_store

.Lsc_tiny:
    test    eax, eax
    jnz     .Lsc_pi2
    vmovq   rax, xmm12
    test    rax, rax
    jnz     .Lsc_pi
    vdivsd  xmm0, xmm0, xmm1            # y / x
    # If result is subnormal (exponent == 0), force FE_UNDERFLOW to match glibc.
    vmovq   rax, xmm0
    movabs  r11, 0x7FF0000000000000
    test    rax, r11
    jnz     .Lsc_store
    vmulsd  xmm2, xmm0, xmm0            # raises FE_UNDERFLOW

.Lsc_store:
    vmovsd  qword ptr [rdx], xmm0
    add     rdx, 8
    dec     r8
    jnz     .Lsc_loop
    jmp     r9

.size atan2_inexact_f64, .-atan2_inexact_f64

# ---------------------------------------------------------------------------
# Read-only constants: clean-room IEEE-754 bounds, pi/4 split, and degree-10
# minimax polynomial coefficients for (atan(r) - r) / r^3 on [0, tan(pi/8)].
# ---------------------------------------------------------------------------
.section .rodata
.p2align 5
.Labs_mask:
    .quad 0x7FFFFFFFFFFFFFFF, 0x7FFFFFFFFFFFFFFF, 0x7FFFFFFFFFFFFFFF, 0x7FFFFFFFFFFFFFFF
.Lsign_bit:
    .quad 0x8000000000000000, 0x8000000000000000, 0x8000000000000000, 0x8000000000000000
.Lone:
    .quad 0x3FF0000000000000, 0x3FF0000000000000, 0x3FF0000000000000, 0x3FF0000000000000
.Ltwo:
    .quad 0x4000000000000000, 0x4000000000000000, 0x4000000000000000, 0x4000000000000000
.Lfour:
    .quad 0x4010000000000000, 0x4010000000000000, 0x4010000000000000, 0x4010000000000000
.Llo_b:
    .quad 0x20B0000000000000, 0x20B0000000000000, 0x20B0000000000000, 0x20B0000000000000
.Lhi_b_m1:
    .quad 0x5F2FFFFFFFFFFFFF, 0x5F2FFFFFFFFFFFFF, 0x5F2FFFFFFFFFFFFF, 0x5F2FFFFFFFFFFFFF
.Lmax_diff_m1:
    .quad 0x0EFFFFFFFFFFFFFF, 0x0EFFFFFFFFFFFFFF, 0x0EFFFFFFFFFFFFFF, 0x0EFFFFFFFFFFFFFF
.Ltan_pi8:
    .quad 0x3FDA827999FCEF32, 0x3FDA827999FCEF32, 0x3FDA827999FCEF32, 0x3FDA827999FCEF32
.Lpi4_hi:
    .quad 0x3FE921FB54442D18, 0x3FE921FB54442D18, 0x3FE921FB54442D18, 0x3FE921FB54442D18
.Lpi4_lo:
    .quad 0x3C81A62633145C07, 0x3C81A62633145C07, 0x3C81A62633145C07, 0x3C81A62633145C07
.Lc0:
    .quad 0xBFD5555555555555, 0xBFD5555555555555, 0xBFD5555555555555, 0xBFD5555555555555
.Lc1:
    .quad 0x3FC999999999934C, 0x3FC999999999934C, 0x3FC999999999934C, 0x3FC999999999934C
.Lc2:
    .quad 0xBFC2492492436201, 0xBFC2492492436201, 0xBFC2492492436201, 0xBFC2492492436201
.Lc3:
    .quad 0x3FBC71C71853D7FA, 0x3FBC71C71853D7FA, 0x3FBC71C71853D7FA, 0x3FBC71C71853D7FA
.Lc4:
    .quad 0xBFB745D0B28A7E37, 0xBFB745D0B28A7E37, 0xBFB745D0B28A7E37, 0xBFB745D0B28A7E37
.Lc5:
    .quad 0x3FB3B1263064F6B9, 0x3FB3B1263064F6B9, 0x3FB3B1263064F6B9, 0x3FB3B1263064F6B9
.Lc6:
    .quad 0xBFB10FA77B1A6D57, 0xBFB10FA77B1A6D57, 0xBFB10FA77B1A6D57, 0xBFB10FA77B1A6D57
.Lc7:
    .quad 0x3FADFE6497E96323, 0x3FADFE6497E96323, 0x3FADFE6497E96323, 0x3FADFE6497E96323
.Lc8:
    .quad 0xBFAA0999C632B6ED, 0xBFAA0999C632B6ED, 0xBFAA0999C632B6ED, 0xBFAA0999C632B6ED
.Lc9:
    .quad 0x3FA4162C02B1DDA3, 0x3FA4162C02B1DDA3, 0x3FA4162C02B1DDA3, 0x3FA4162C02B1DDA3
.Lc10:
    .quad 0xBF93A31B1C0FD3B7, 0xBF93A31B1C0FD3B7, 0xBF93A31B1C0FD3B7, 0xBF93A31B1C0FD3B7

.Lhi_b:
    .quad 0x5F30000000000000
.Lmax_diff:
    .quad 0x0F00000000000000
.Lscale_up:
    .quad 0x6570000000000000
.Lscale_dn:
    .quad 0x1A70000000000000
.Lpi_hi:
    .quad 0x400921FB54442D18
.Lpi2_hi:
    .quad 0x3FF921FB54442D18
.Lpi34_hi:
    .quad 0x4002D97C7F3321D2

.section .note.GNU-stack,"",@progbits
