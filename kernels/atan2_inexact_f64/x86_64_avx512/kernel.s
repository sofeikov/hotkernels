.intel_syntax noprefix
# void atan2_inexact_f64(const double *y, const double *x, double *out, size_t n);
#
# rdi = y, rsi = x, rdx = out, rcx = n. out[i] = atan2(y[i], x[i]) within 1 ULP.
#
# Clean-room AVX-512 (x86-64-v4) IEEE-754 double-precision atan2 with no
# lookup table and no dependency on any C library. Processes 8 elements
# (1 ZMM vector) per iteration using opmask registers (k1..k6) for swap,
# domain check, sign, reduction, and zero-masked error terms, with hot
# constants kept in zmm16..zmm27. Out may alias y or x.

.text
.globl atan2_inexact_f64
.type atan2_inexact_f64, @function
.p2align 6
atan2_inexact_f64:
    vbroadcastsd zmm16, [rip + .Labs_mask]
    vbroadcastsd zmm17, [rip + .Lsign_bit]
    vbroadcastsd zmm18, [rip + .Lone]
    vbroadcastsd zmm19, [rip + .Llo_b]
    vbroadcastsd zmm20, [rip + .Lhi_b_m1]
    vbroadcastsd zmm21, [rip + .Lmax_diff_m1]
    vbroadcastsd zmm22, [rip + .Ltan_pi8]
    vbroadcastsd zmm23, [rip + .Lneg_one]
    vbroadcastsd zmm24, [rip + .Ltwo]
    vbroadcastsd zmm25, [rip + .Lfour]
    vbroadcastsd zmm26, [rip + .Lpi4_hi]
    vbroadcastsd zmm27, [rip + .Lpi4_lo]

    cmp     rcx, 8
    jb      .Ltail

.p2align 6
.Lvec8:
    vmovupd zmm0, [rdi]                 # y
    vmovupd zmm1, [rsi]                 # x

    vpandq  zmm2, zmm0, zmm16           # ay
    vpandq  zmm3, zmm1, zmm16           # ax

    # Unsigned compare (bit 63 of ay, ax is 0; NaN > finite).
    vpcmpuq k1, zmm2, zmm3, 6           # swap = (ay > ax)
    vblendmpd zmm5{k1}, zmm3, zmm2      # u = max(ay, ax)
    vblendmpd zmm6{k1}, zmm2, zmm3      # v = min(ay, ax)

    # Domain check: (u == 0 || u in [2^-500, 2^500)) AND (v == 0 || u - v < 240 << 52).
    vptestmq k2, zmm5, zmm5             # u_nz = (u != 0)
    vpcmpuq k3, zmm19, zmm5, 6          # u < LO_B
    kandw   k3, k3, k2                  # (u < LO_B) & (u != 0)
    vpcmpuq k4, zmm5, zmm20, 6          # u >= HI_B (incl. inf, NaN)
    korw    k3, k3, k4

    vptestmq k4, zmm6, zmm6             # v != 0
    vpsubq  zmm10, zmm5, zmm6           # u - v
    vpcmpuq k5, zmm10, zmm21, 6         # u - v >= 240 << 52
    kandw   k4, k4, k5
    kortestw k3, k4
    jnz     .Lvec8_slow

    # Save y_sign in zmm0, x_neg mask in k4 (bit 63 set iff x sign bit set).
    vpandq  zmm0, zmm0, zmm17           # y_sign
    vptestmq k4, zmm1, zmm17            # x_neg

    # Reduction test: v > u * TAN_PI8.
    vmulpd  zmm7, zmm5, zmm22
    vcmppd  k5, zmm6, zmm7, 14          # red = (v > u * TAN_PI8), _CMP_GT_OS

    vsubpd  zmm8, zmm6, zmm5            # num_red = v - u
    vaddpd  zmm9, zmm6, zmm5            # den_red = v + u
    vblendmpd zmm10{k5}, zmm6, zmm8     # num
    vblendmpd zmm2{k5}, zmm5, zmm9      # den_raw
    vblendmpd zmm11{k2}, zmm18, zmm2    # den = (u == 0) ? 1.0 : den_raw

    # Single division: inv_den = 1.0 / den.
    vdivpd  zmm12, zmm18, zmm11         # inv_den

    # num_lo = red ? (v - (u + num_red)) : 0
    # den_lo = red ? (v - (den_red - u)) : 0
    vaddpd  zmm2, zmm5, zmm8            # u + num_red
    vsubpd  zmm2{k5}{z}, zmm6, zmm2     # num_lo
    vsubpd  zmm3, zmm9, zmm5            # den_red - u
    vsubpd  zmm3{k5}{z}, zmm6, zmm3     # den_lo

    # Octant sign s (+1.0 or -1.0) in zmm8, multiple qf in zmm9.
    kxorw   k6, k4, k1                  # flip = x_neg ^ swap
    vblendmpd zmm8{k6}, zmm18, zmm23    # s = flip ? -1.0 : +1.0

    vmovdqa64 zmm1{k4}{z}, zmm25        # x_neg ? 4.0 : 0.0
    vblendmpd zmm9{k1}, zmm1, zmm24     # q0 = swap ? 2.0 : (x_neg ? 4.0 : 0.0)
    vaddpd  zmm9{k5}, zmm9, zmm8        # qf = red ? q0 + s : q0

    # r = num * inv_den; r_lo = ((num - r*den) + (num_lo - r*den_lo)) * inv_den.
    vmulpd  zmm5, zmm10, zmm12          # r
    vfnmadd231pd zmm10, zmm5, zmm11     # rem = num - r * den
    vfnmadd231pd zmm2, zmm5, zmm3       # rem_lo = num_lo - r * den_lo
    vaddpd  zmm10, zmm10, zmm2
    vmulpd  zmm10, zmm10, zmm12         # r_lo

    # t = r * r, t2 = t * t.
    vmulpd  zmm6, zmm5, zmm5            # t
    vmulpd  zmm7, zmm6, zmm6            # t2

    # 2-way Horner for P(t) = c0 + c1*t + ... + c10*t^10.
    vbroadcastsd zmm2, [rip + .Lc10]
    vbroadcastsd zmm3, [rip + .Lc9]
    vfmadd213pd zmm2, zmm7, [rip + .Lc8]{1to8}
    vfmadd213pd zmm3, zmm7, [rip + .Lc7]{1to8}
    vfmadd213pd zmm2, zmm7, [rip + .Lc6]{1to8}
    vfmadd213pd zmm3, zmm7, [rip + .Lc5]{1to8}
    vfmadd213pd zmm2, zmm7, [rip + .Lc4]{1to8}
    vfmadd213pd zmm3, zmm7, [rip + .Lc3]{1to8}
    vfmadd213pd zmm2, zmm7, [rip + .Lc2]{1to8}
    vfmadd213pd zmm3, zmm7, [rip + .Lc1]{1to8}
    vfmadd213pd zmm2, zmm7, [rip + .Lc0]{1to8}
    vfmadd231pd zmm2, zmm6, zmm3        # p = pe + t * po

    # poly = (r * t) * p; atan_lo = poly + r_lo * (1 - t * (1 - t)).
    vmulpd  zmm3, zmm5, zmm6            # r * t
    vmulpd  zmm2, zmm3, zmm2            # poly
    vsubpd  zmm3, zmm18, zmm6           # 1 - t
    vfnmadd213pd zmm3, zmm6, zmm18      # corr = 1 - t * (1 - t)
    vfmadd231pd zmm2, zmm10, zmm3       # atan_lo

    # Base angle: b_hi = qf * PI4_HI, b_lo = (qf * PI4_HI - b_hi) + qf * PI4_LO.
    vmulpd  zmm3, zmm9, zmm26           # b_hi
    vmovapd zmm4, zmm9
    vfmsub213pd zmm4, zmm26, zmm3       # qf * PI4_HI - b_hi
    vfmadd231pd zmm4, zmm9, zmm27       # b_lo

    # res = (b_hi + (s * r + (b_lo + s * atan_lo))) | y_sign.
    vfmadd231pd zmm4, zmm8, zmm2        # b_lo + s * atan_lo
    vfmadd231pd zmm4, zmm8, zmm5        # mid
    vaddpd  zmm3, zmm3, zmm4            # res
    vporq   zmm3, zmm3, zmm0            # copysign(res, y)

    vmovupd [rdx], zmm3
    add     rdi, 64
    add     rsi, 64
    add     rdx, 64
    sub     rcx, 8
    cmp     rcx, 8
    jae     .Lvec8

.Ltail:
    test    rcx, rcx
    jz      .Ldone
    mov     r8, rcx
    lea     r9, [rip + .Ldone]
    jmp     .Lscalar

.Lvec8_slow:
    mov     r8, 8
    lea     r9, [rip + .Lvec8_slow_ret]
    jmp     .Lscalar
.Lvec8_slow_ret:
    sub     rcx, 8
    cmp     rcx, 8
    jae     .Lvec8
    jmp     .Ltail

.Ldone:
    vzeroupper
    ret

# ---------------------------------------------------------------------------
# Scalar fallback: computes r8 elements from rdi (y) and rsi (x) into rdx (out),
# advancing rdi, rsi, rdx, and jumping to r9. Preserves rcx, zmm16..zmm27.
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
    vmovq   xmm11, r11
    mov     r11, r10
    shr     r11, 63
    shl     r11, 63                     # x_sign
    vmovq   xmm12, r11

    movabs  r11, 0x7FFFFFFFFFFFFFFF
    and     rax, r11                    # ay_b
    and     r10, r11                    # ax_b
    movabs  r11, 0x7FF0000000000000     # INF_BITS

    cmp     rax, r11
    ja      .Lsc_nan
    cmp     r10, r11
    ja      .Lsc_nan

    test    rax, rax
    jz      .Lsc_y_zero
    test    r10, r10
    jz      .Lsc_pi2

    cmp     rax, r11
    je      .Lsc_y_inf
    cmp     r10, r11
    je      .Lsc_x_inf

    cmp     rax, r10
    mov     r11, rax
    cmovb   r11, r10                    # u_b
    cmovb   r10, rax                    # v_b
    seta    al
    movzx   eax, al                     # swap

    sub     r10, r11
    neg     r10                         # u_b - v_b
    cmp     r10, [rip + .Lmax_diff]
    jae     .Lsc_tiny

    vandpd  xmm2, xmm0, xmm16           # ay
    vandpd  xmm3, xmm1, xmm16           # ax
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
    test    eax, eax
    jnz     .Lsc_swapped
    vmovsd  xmm4, xmm4, xmm3
    vmovsd  xmm5, xmm5, xmm2
    jmp     .Lsc_uv_ready
.Lsc_swapped:
    vmovsd  xmm4, xmm4, xmm2
    vmovsd  xmm5, xmm5, xmm3
.Lsc_uv_ready:
    vmulsd  xmm6, xmm4, xmm22
    vcomisd xmm5, xmm6
    seta    r10b
    movzx   r10d, r10b                  # reduce

    test    r10d, r10d
    jnz     .Lsc_reduced
    vmovsd  xmm6, xmm6, xmm5
    vmovsd  xmm7, xmm7, xmm4
    vxorpd  xmm2, xmm2, xmm2
    vxorpd  xmm3, xmm3, xmm3
    jmp     .Lsc_div
.Lsc_reduced:
    vsubsd  xmm6, xmm5, xmm4
    vaddsd  xmm7, xmm5, xmm4
    vaddsd  xmm2, xmm4, xmm6
    vsubsd  xmm2, xmm5, xmm2
    vsubsd  xmm3, xmm7, xmm4
    vsubsd  xmm3, xmm5, xmm3

.Lsc_div:
    vdivsd  xmm8, xmm18, xmm7
    vmulsd  xmm9, xmm6, xmm8
    vfnmadd231sd xmm6, xmm9, xmm7
    vfnmadd231sd xmm2, xmm9, xmm3
    vaddsd  xmm6, xmm6, xmm2
    vmulsd  xmm6, xmm6, xmm8

    vmulsd  xmm7, xmm9, xmm9
    vmulsd  xmm8, xmm7, xmm7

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
    vfmadd231sd xmm2, xmm7, xmm3

    vmulsd  xmm3, xmm9, xmm7
    vmulsd  xmm2, xmm3, xmm2
    vsubsd  xmm3, xmm18, xmm7
    vfnmadd213sd xmm3, xmm7, xmm18
    vfmadd231sd xmm2, xmm6, xmm3

    vmovq   r11, xmm12
    shr     r11, 63
    xor     eax, r11d                   # flip
    vmovsd  xmm8, xmm8, xmm18
    test    eax, eax
    jz      .Lsc_s_pos
    vxorpd  xmm8, xmm8, xmm17           # -1.0
.Lsc_s_pos:
    cmp     eax, r11d
    jne     .Lsc_q2
    shl     r11d, 2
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
    vcvtsi2sd xmm3, xmm3, r11d
    vmulsd  xmm5, xmm3, xmm26
    vmovsd  xmm6, xmm6, xmm3
    vfmsub213sd xmm6, xmm26, xmm5
    vfmadd231sd xmm6, xmm3, xmm27
    vfmadd231sd xmm6, xmm8, xmm2
    vfmadd231sd xmm6, xmm8, xmm9
    vaddsd  xmm0, xmm5, xmm6
    vorpd   xmm0, xmm0, xmm11
    jmp     .Lsc_store

.Lsc_nan:
    vaddsd  xmm0, xmm0, xmm1
    jmp     .Lsc_store

.Lsc_y_zero:
    vmovq   rax, xmm12
    test    rax, rax
    jz      .Lsc_store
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
    vmovsd  xmm0, xmm26, xmm26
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
    vmovsd  xmm0, xmm0, xmm11
    jmp     .Lsc_store

.Lsc_tiny:
    test    eax, eax
    jnz     .Lsc_pi2
    vmovq   rax, xmm12
    test    rax, rax
    jnz     .Lsc_pi
    vdivsd  xmm0, xmm0, xmm1
    vmovq   rax, xmm0
    movabs  r11, 0x7FF0000000000000
    test    rax, r11
    jnz     .Lsc_store
    vmulsd  xmm2, xmm0, xmm0

.Lsc_store:
    vmovsd  qword ptr [rdx], xmm0
    add     rdx, 8
    dec     r8
    jnz     .Lsc_loop
    jmp     r9

.size atan2_inexact_f64, .-atan2_inexact_f64

.section .rodata
.p2align 3
.Labs_mask:   .quad 0x7FFFFFFFFFFFFFFF
.Lsign_bit:   .quad 0x8000000000000000
.Lone:        .quad 0x3FF0000000000000
.Lneg_one:    .quad 0xBFF0000000000000
.Ltwo:        .quad 0x4000000000000000
.Lfour:       .quad 0x4010000000000000
.Llo_b:       .quad 0x20B0000000000000
.Lhi_b_m1:    .quad 0x5F2FFFFFFFFFFFFF
.Lmax_diff_m1:.quad 0x0EFFFFFFFFFFFFFF
.Ltan_pi8:    .quad 0x3FDA827999FCEF32
.Lpi4_hi:     .quad 0x3FE921FB54442D18
.Lpi4_lo:     .quad 0x3C81A62633145C07
.Lc0:         .quad 0xBFD5555555555555
.Lc1:         .quad 0x3FC999999999934C
.Lc2:         .quad 0xBFC2492492436201
.Lc3:         .quad 0x3FBC71C71853D7FA
.Lc4:         .quad 0xBFB745D0B28A7E37
.Lc5:         .quad 0x3FB3B1263064F6B9
.Lc6:         .quad 0xBFB10FA77B1A6D57
.Lc7:         .quad 0x3FADFE6497E96323
.Lc8:         .quad 0xBFAA0999C632B6ED
.Lc9:         .quad 0x3FA4162C02B1DDA3
.Lc10:        .quad 0xBF93A31B1C0FD3B7
.Lhi_b:       .quad 0x5F30000000000000
.Lmax_diff:   .quad 0x0F00000000000000
.Lscale_up:   .quad 0x6570000000000000
.Lscale_dn:   .quad 0x1A70000000000000
.Lpi_hi:      .quad 0x400921FB54442D18
.Lpi2_hi:     .quad 0x3FF921FB54442D18
.Lpi34_hi:    .quad 0x4002D97C7F3321D2

.section .note.GNU-stack,"",@progbits
