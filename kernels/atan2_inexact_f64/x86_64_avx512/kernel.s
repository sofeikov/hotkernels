.intel_syntax noprefix
# void atan2_inexact_f64(const double *y, const double *x, double *out, size_t n);
#
# rdi = y, rsi = x, rdx = out, rcx = n. out[i] = atan2(y[i], x[i]) within 1 ULP.
#
# Clean-room AVX-512 (x86-64-v4) IEEE-754 double-precision atan2 with no
# lookup table and no dependency on any C library.
# v2: 2x-unrolled main loop (16 double lanes per iteration) overlapping two
# independent 512-bit vdivpd instructions using zmm0..zmm25 as working
# registers and zmm26..zmm31 for core constants. Out may alias y or x.

.text
.globl atan2_inexact_f64
.type atan2_inexact_f64, @function
.p2align 6
atan2_inexact_f64:
    vbroadcastsd zmm26, [rip + .Lpi4_hi]
    vbroadcastsd zmm27, [rip + .Lpi4_lo]
    vbroadcastsd zmm28, [rip + .Labs_mask]
    vbroadcastsd zmm29, [rip + .Lsign_bit]
    vbroadcastsd zmm30, [rip + .Lone]
    vbroadcastsd zmm31, [rip + .Lneg_one]

    cmp     rcx, 16
    jb      .Lvec8_check

.p2align 6
.Lvec16:
    vmovupd zmm0, [rdi]                 # yA
    vmovupd zmm1, [rdi + 64]            # yB
    vmovupd zmm2, [rsi]                 # xA
    vmovupd zmm3, [rsi + 64]            # xB

    vpandq  zmm4, zmm0, zmm28           # ayA
    vpandq  zmm5, zmm1, zmm28           # ayB
    vpandq  zmm6, zmm2, zmm28           # axA
    vpandq  zmm7, zmm3, zmm28           # axB

    # swap = (ay > ax); u = max(ay, ax); v = min(ay, ax).
    vpcmpuq k1, zmm4, zmm6, 6           # swapA
    vpcmpuq k5, zmm5, zmm7, 6           # swapB
    vblendmpd zmm8{k1}, zmm6, zmm4      # uA
    vblendmpd zmm9{k5}, zmm7, zmm5      # uB
    vblendmpd zmm10{k1}, zmm4, zmm6     # vA
    vblendmpd zmm11{k5}, zmm5, zmm7     # vB

    # Domain check on A and B.
    vptestmq k2, zmm8, zmm8             # u_nzA
    vpcmpuq k3, zmm8, [rip + .Llo_b]{1to8}, 1 # uA < LO_B
    kandw   k3, k3, k2
    vpcmpuq k4, zmm8, [rip + .Lhi_b_m1]{1to8}, 6
    korw    k3, k3, k4
    vptestmq k4, zmm10, zmm10           # vA != 0
    vpsubq  zmm12, zmm8, zmm10          # uA - vA
    vpcmpuq k6, zmm12, [rip + .Lmax_diff_m1]{1to8}, 6
    kandw   k4, k4, k6
    kortestw k3, k4
    jnz     .Lvec16_slow

    vptestmq k6, zmm9, zmm9             # u_nzB
    vpcmpuq k3, zmm9, [rip + .Llo_b]{1to8}, 1 # uB < LO_B
    kandw   k3, k3, k6
    vpcmpuq k4, zmm9, [rip + .Lhi_b_m1]{1to8}, 6
    korw    k3, k3, k4
    vptestmq k4, zmm11, zmm11           # vB != 0
    vpsubq  zmm13, zmm9, zmm11          # uB - vB
    vpcmpuq k7, zmm13, [rip + .Lmax_diff_m1]{1to8}, 6
    kandw   k4, k4, k7
    kortestw k3, k4
    jnz     .Lvec16_slow

    # Save y_sign in zmm0/zmm1; x_neg masks in k3/k4.
    vpandq  zmm0, zmm0, zmm29           # y_signA
    vpandq  zmm1, zmm1, zmm29           # y_signB
    vptestmq k3, zmm2, zmm29            # x_negA
    vptestmq k4, zmm3, zmm29            # x_negB

    # Octant sign s (+1/-1) -> zmm16/zmm17, base multiple q0 -> zmm18/zmm19.
    kxorw   k7, k3, k1                  # flipA = x_negA ^ swapA
    vblendmpd zmm16{k7}, zmm30, zmm31   # sA
    vbroadcastsd zmm2{k3}{z}, [rip + .Lfour]
    vblendmpd zmm18{k1}, zmm2, [rip + .Ltwo]{1to8} # q0A

    kxorw   k7, k4, k5                  # flipB = x_negB ^ swapB
    vblendmpd zmm17{k7}, zmm30, zmm31   # sB
    vbroadcastsd zmm3{k4}{z}, [rip + .Lfour]
    vblendmpd zmm19{k5}, zmm3, [rip + .Ltwo]{1to8} # q0B

    # Reduction test: v > u * TAN_PI8.
    vmulpd  zmm4, zmm8, [rip + .Ltan_pi8]{1to8}
    vmulpd  zmm5, zmm9, [rip + .Ltan_pi8]{1to8}
    vcmppd  k1, zmm10, zmm4, 14         # redA
    vcmppd  k5, zmm11, zmm5, 14         # redB

    vsubpd  zmm4, zmm10, zmm8           # num_redA = vA - uA
    vsubpd  zmm5, zmm11, zmm9           # num_redB = vB - uB
    vaddpd  zmm6, zmm10, zmm8           # den_redA = vA + uA
    vaddpd  zmm7, zmm11, zmm9           # den_redB = vB + uB
    vblendmpd zmm12{k1}, zmm10, zmm4    # numA
    vblendmpd zmm13{k5}, zmm11, zmm5    # numB
    vblendmpd zmm2{k1}, zmm8, zmm6      # den_rawA
    vblendmpd zmm3{k5}, zmm9, zmm7      # den_rawB
    vblendmpd zmm14{k2}, zmm30, zmm2    # denA
    vblendmpd zmm15{k6}, zmm30, zmm3    # denB

    # Issue BOTH divisions back-to-back while computing num_lo, den_lo, qf.
    vdivpd  zmm20, zmm30, zmm14         # inv_denA
    vdivpd  zmm21, zmm30, zmm15         # inv_denB

    vaddpd  zmm2, zmm8, zmm4
    vaddpd  zmm3, zmm9, zmm5
    vsubpd  zmm2{k1}{z}, zmm10, zmm2    # num_loA
    vsubpd  zmm3{k5}{z}, zmm11, zmm3    # num_loB
    vsubpd  zmm4, zmm6, zmm8
    vsubpd  zmm5, zmm7, zmm9
    vsubpd  zmm4{k1}{z}, zmm10, zmm4    # den_loA
    vsubpd  zmm5{k5}{z}, zmm11, zmm5    # den_loB

    vaddpd  zmm18{k1}, zmm18, zmm16     # qfA
    vaddpd  zmm19{k5}, zmm19, zmm17     # qfB

    # r = num * inv_den; r_lo = ((num - r*den) + (num_lo - r*den_lo)) * inv_den.
    vmulpd  zmm6, zmm12, zmm20          # rA
    vmulpd  zmm7, zmm13, zmm21          # rB
    vfnmadd231pd zmm12, zmm6, zmm14     # remA
    vfnmadd231pd zmm13, zmm7, zmm15     # remB
    vfnmadd231pd zmm2, zmm6, zmm4       # rem_loA
    vfnmadd231pd zmm3, zmm7, zmm5       # rem_loB
    vaddpd  zmm12, zmm12, zmm2
    vaddpd  zmm13, zmm13, zmm3
    vmulpd  zmm12, zmm12, zmm20         # r_loA
    vmulpd  zmm13, zmm13, zmm21         # r_loB

    # t = r * r, t2 = t * t.
    vmulpd  zmm8, zmm6, zmm6            # tA
    vmulpd  zmm9, zmm7, zmm7            # tB
    vmulpd  zmm10, zmm8, zmm8           # t2A
    vmulpd  zmm11, zmm9, zmm9           # t2B

    # 2-way Horner for P(t) = c0 + ... + c10*t^10.
    vbroadcastsd zmm2, [rip + .Lc10]
    vbroadcastsd zmm4, [rip + .Lc9]
    vmovapd zmm3, zmm2
    vmovapd zmm5, zmm4
    vfmadd213pd zmm2, zmm10, [rip + .Lc8]{1to8}
    vfmadd213pd zmm3, zmm11, [rip + .Lc8]{1to8}
    vfmadd213pd zmm4, zmm10, [rip + .Lc7]{1to8}
    vfmadd213pd zmm5, zmm11, [rip + .Lc7]{1to8}
    vfmadd213pd zmm2, zmm10, [rip + .Lc6]{1to8}
    vfmadd213pd zmm3, zmm11, [rip + .Lc6]{1to8}
    vfmadd213pd zmm4, zmm10, [rip + .Lc5]{1to8}
    vfmadd213pd zmm5, zmm11, [rip + .Lc5]{1to8}
    vfmadd213pd zmm2, zmm10, [rip + .Lc4]{1to8}
    vfmadd213pd zmm3, zmm11, [rip + .Lc4]{1to8}
    vfmadd213pd zmm4, zmm10, [rip + .Lc3]{1to8}
    vfmadd213pd zmm5, zmm11, [rip + .Lc3]{1to8}
    vfmadd213pd zmm2, zmm10, [rip + .Lc2]{1to8}
    vfmadd213pd zmm3, zmm11, [rip + .Lc2]{1to8}
    vfmadd213pd zmm4, zmm10, [rip + .Lc1]{1to8}
    vfmadd213pd zmm5, zmm11, [rip + .Lc1]{1to8}
    vfmadd213pd zmm2, zmm10, [rip + .Lc0]{1to8}
    vfmadd213pd zmm3, zmm11, [rip + .Lc0]{1to8}
    vfmadd231pd zmm2, zmm8, zmm4        # pA
    vfmadd231pd zmm3, zmm9, zmm5        # pB

    # poly = (r * t) * p; atan_lo = poly + r_lo * (1 - t * (1 - t)).
    vmulpd  zmm4, zmm6, zmm8            # rA * tA
    vmulpd  zmm5, zmm7, zmm9            # rB * tB
    vmulpd  zmm2, zmm4, zmm2            # polyA
    vmulpd  zmm3, zmm5, zmm3            # polyB
    vsubpd  zmm4, zmm30, zmm8           # 1 - tA
    vsubpd  zmm5, zmm30, zmm9           # 1 - tB
    vfnmadd213pd zmm4, zmm8, zmm30      # corrA
    vfnmadd213pd zmm5, zmm9, zmm30      # corrB
    vfmadd231pd zmm2, zmm12, zmm4       # atan_loA
    vfmadd231pd zmm3, zmm13, zmm5       # atan_loB

    # Base angle: b_hi = qf * PI4_HI, b_lo = (qf * PI4_HI - b_hi) + qf * PI4_LO.
    vmulpd  zmm4, zmm18, zmm26          # b_hiA
    vmulpd  zmm5, zmm19, zmm26          # b_hiB
    vmovapd zmm8, zmm18
    vmovapd zmm9, zmm19
    vfmsub213pd zmm8, zmm26, zmm4
    vfmsub213pd zmm9, zmm26, zmm5
    vfmadd231pd zmm8, zmm18, zmm27      # b_loA
    vfmadd231pd zmm9, zmm19, zmm27      # b_loB

    vfmadd231pd zmm8, zmm16, zmm2       # b_loA + sA * atan_loA
    vfmadd231pd zmm9, zmm17, zmm3       # b_loB + sB * atan_loB
    vfmadd231pd zmm8, zmm16, zmm6       # midA
    vfmadd231pd zmm9, zmm17, zmm7       # midB
    vaddpd  zmm4, zmm4, zmm8            # resA
    vaddpd  zmm5, zmm5, zmm9            # resB
    vporq   zmm4, zmm4, zmm0            # copysign(resA, yA)
    vporq   zmm5, zmm5, zmm1            # copysign(resB, yB)

    vmovupd [rdx], zmm4
    vmovupd [rdx + 64], zmm5
    add     rdi, 128
    add     rsi, 128
    add     rdx, 128
    sub     rcx, 16
    cmp     rcx, 16
    jae     .Lvec16

.Lvec8_check:
    cmp     rcx, 8
    jb      .Ltail

.p2align 6
.Lvec8:
    vmovupd zmm0, [rdi]                 # y
    vmovupd zmm1, [rsi]                 # x

    vpandq  zmm2, zmm0, zmm28           # ay
    vpandq  zmm3, zmm1, zmm28           # ax

    vpcmpuq k1, zmm2, zmm3, 6           # swap = (ay > ax)
    vblendmpd zmm5{k1}, zmm3, zmm2      # u
    vblendmpd zmm6{k1}, zmm2, zmm3      # v

    vptestmq k2, zmm5, zmm5             # u_nz
    vpcmpuq k3, zmm5, [rip + .Llo_b]{1to8}, 1
    kandw   k3, k3, k2
    vpcmpuq k4, zmm5, [rip + .Lhi_b_m1]{1to8}, 6
    korw    k3, k3, k4
    vptestmq k4, zmm6, zmm6
    vpsubq  zmm10, zmm5, zmm6
    vpcmpuq k5, zmm10, [rip + .Lmax_diff_m1]{1to8}, 6
    kandw   k4, k4, k5
    kortestw k3, k4
    jnz     .Lvec8_slow

    vpandq  zmm0, zmm0, zmm29           # y_sign
    vptestmq k4, zmm1, zmm29            # x_neg

    vmulpd  zmm7, zmm5, [rip + .Ltan_pi8]{1to8}
    vcmppd  k5, zmm6, zmm7, 14          # red

    vsubpd  zmm8, zmm6, zmm5            # num_red
    vaddpd  zmm9, zmm6, zmm5            # den_red
    vblendmpd zmm10{k5}, zmm6, zmm8     # num
    vblendmpd zmm2{k5}, zmm5, zmm9      # den_raw
    vblendmpd zmm11{k2}, zmm30, zmm2    # den

    vdivpd  zmm12, zmm30, zmm11         # inv_den

    vaddpd  zmm2, zmm5, zmm8
    vsubpd  zmm2{k5}{z}, zmm6, zmm2     # num_lo
    vsubpd  zmm3, zmm9, zmm5
    vsubpd  zmm3{k5}{z}, zmm6, zmm3     # den_lo

    kxorw   k6, k4, k1
    vblendmpd zmm8{k6}, zmm30, zmm31    # s
    vbroadcastsd zmm1{k4}{z}, [rip + .Lfour]
    vblendmpd zmm9{k1}, zmm1, [rip + .Ltwo]{1to8}
    vaddpd  zmm9{k5}, zmm9, zmm8        # qf

    vmulpd  zmm5, zmm10, zmm12          # r
    vfnmadd231pd zmm10, zmm5, zmm11
    vfnmadd231pd zmm2, zmm5, zmm3
    vaddpd  zmm10, zmm10, zmm2
    vmulpd  zmm10, zmm10, zmm12         # r_lo

    vmulpd  zmm6, zmm5, zmm5            # t
    vmulpd  zmm7, zmm6, zmm6            # t2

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
    vfmadd231pd zmm2, zmm6, zmm3

    vmulpd  zmm3, zmm5, zmm6
    vmulpd  zmm2, zmm3, zmm2
    vsubpd  zmm3, zmm30, zmm6
    vfnmadd213pd zmm3, zmm6, zmm30
    vfmadd231pd zmm2, zmm10, zmm3

    vmulpd  zmm3, zmm9, zmm26
    vmovapd zmm4, zmm9
    vfmsub213pd zmm4, zmm26, zmm3
    vfmadd231pd zmm4, zmm9, zmm27
    vfmadd231pd zmm4, zmm8, zmm2
    vfmadd231pd zmm4, zmm8, zmm5
    vaddpd  zmm3, zmm3, zmm4
    vporq   zmm3, zmm3, zmm0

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

.Lvec16_slow:
    mov     r8, 16
    lea     r9, [rip + .Lvec16_slow_ret]
    jmp     .Lscalar
.Lvec16_slow_ret:
    sub     rcx, 16
    cmp     rcx, 16
    jae     .Lvec16
    jmp     .Lvec8_check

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
# advancing rdi, rsi, rdx, and jumping to r9. Preserves rcx, zmm26..zmm31.
# ---------------------------------------------------------------------------
.p2align 4
.Lscalar:
.Lsc_loop:
    vmovsd  xmm0, qword ptr [rdi]       # y
    vmovsd  xmm1, qword ptr [rsi]       # x
    add     rdi, 8
    add     rsi, 8
    vmovq   rax, xmm0
    vmovq   r10, xmm1
    mov     r11, rax
    shr     r11, 63
    shl     r11, 63
    vmovq   xmm11, r11                  # y_sign
    mov     r11, r10
    shr     r11, 63
    shl     r11, 63
    vmovq   xmm12, r11                  # x_sign

    movabs  r11, 0x7FFFFFFFFFFFFFFF
    and     rax, r11
    and     r10, r11
    movabs  r11, 0x7FF0000000000000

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
    cmovb   r11, r10
    cmovb   r10, rax
    seta    al
    movzx   eax, al

    sub     r10, r11
    neg     r10
    cmp     r10, [rip + .Lmax_diff]
    jae     .Lsc_tiny

    vandpd  xmm2, xmm0, xmm28
    vandpd  xmm3, xmm1, xmm28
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
    vmulsd  xmm6, xmm4, [rip + .Ltan_pi8]
    vcomisd xmm5, xmm6
    seta    r10b
    movzx   r10d, r10b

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
    vdivsd  xmm8, xmm30, xmm7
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
    vsubsd  xmm3, xmm30, xmm7
    vfnmadd213sd xmm3, xmm7, xmm30
    vfmadd231sd xmm2, xmm6, xmm3

    vmovq   r11, xmm12
    shr     r11, 63
    xor     eax, r11d
    vmovsd  xmm8, xmm8, xmm30
    test    eax, eax
    jz      .Lsc_s_pos
    vxorpd  xmm8, xmm8, xmm29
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
