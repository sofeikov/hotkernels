.intel_syntax noprefix
# void arctan2_inexact_f32(const float *y, const float *x, float *out, size_t n);
#
# rdi = y, rsi = x, rdx = out, rcx = n. out[i] = atan2(y[i], x[i]) within 1 ULP
# of exact (<= 2 ULP vs NumPy on macOS ARM64).
#
# Clean-room IEEE-754 single-precision atan2 with no lookup table and no
# dependency on any C library. Mirrors atan2_inexact_f64:
#   - Fast path: u = max(|y|, |x|), v = min(|y|, |x|) via integer compare so
#     NaN always lands in u; fast iff (u == 0 || u in [2^-60, 2^60)) and
#     (v == 0 || exp(u) - exp(v) < 30).
#   - Octant reduction at tan(pi/8) = sqrt(2) - 1, single vdivps, 1-FMA
#     residual r_lo, degree-9 odd minimax polynomial in t = r^2 via 2-way
#     Horner, reconstructed with PI4_HI + PI4_LO and sign(y).
#   - Slow path: NaN -> y + x (FE_INVALID on sNaN), ±inf -> exact IEEE quadrant
#     angles, finite extreme/tiny ratios -> float64 promotion (no scaling).

.text
.globl arctan2_inexact_f32
.type arctan2_inexact_f32, @function
.p2align 4
arctan2_inexact_f32:
    vbroadcastss ymm15, [rip + .Labs_mask]
    vbroadcastss ymm14, [rip + .Lsign_bit]
    vbroadcastss ymm13, [rip + .Lone]

    cmp     rcx, 8
    jb      .Ltail

.p2align 4
.Lvec8:
    vmovups ymm0, [rdi]                 # y
    vmovups ymm1, [rsi]                 # x

    vandps  ymm2, ymm0, ymm15           # ay
    vandps  ymm3, ymm1, ymm15           # ax

    # Bit 31 of ay and ax is 0, so signed vpcmpgtd is exact unsigned >.
    vpcmpgtd ymm4, ymm2, ymm3           # swap = (ay > ax)
    vblendvps ymm5, ymm3, ymm2, ymm4    # u = max(ay, ax)
    vblendvps ymm6, ymm2, ymm3, ymm4    # v = min(ay, ax)

    # Domain check: (u == 0 || u in [2^-60, 2^60)) && (v == 0 || u - v < 30<<23).
    vpxor   ymm9, ymm9, ymm9            # 0
    vpcmpgtd ymm11, ymm5, ymm9          # u_nz
    vmovdqa ymm7, [rip + .Llo_b_v]
    vpcmpgtd ymm7, ymm7, ymm5           # u < LO_B
    vpand   ymm7, ymm7, ymm11
    vpcmpgtd ymm8, ymm5, [rip + .Lhi_b_m1_v] # u >= HI_B (incl inf, NaN)
    vpor    ymm7, ymm7, ymm8

    vpcmpgtd ymm8, ymm6, ymm9           # v != 0
    vpsubd  ymm10, ymm5, ymm6           # u - v
    vpcmpgtd ymm10, ymm10, [rip + .Lmax_diff_m1_v] # u - v >= 30<<23
    vpand   ymm8, ymm8, ymm10
    vpor    ymm7, ymm7, ymm8
    vptest  ymm7, ymm7
    jnz     .Lvec8_slow

    # Save y_sign in ymm0, x_neg mask in ymm1.
    vandps  ymm0, ymm0, ymm14           # y_sign
    vpcmpgtd ymm1, ymm9, ymm1           # x_neg (all-1s iff bit 31 set)

    # Reduction test: v > u * TAN_PI8.
    vmulps  ymm7, ymm5, [rip + .Ltan_pi8_v]
    vcmpps  ymm7, ymm6, ymm7, 14        # red = (v > u * TAN_PI8), _CMP_GT_OS

    vsubps  ymm8, ymm6, ymm5            # num_red = v - u
    vaddps  ymm9, ymm6, ymm5            # den_red = v + u
    vblendvps ymm10, ymm6, ymm8, ymm7   # num
    vblendvps ymm2, ymm5, ymm9, ymm7    # den_raw
    vblendvps ymm11, ymm13, ymm2, ymm11 # den = (u == 0) ? 1.0f : den_raw

    # Single division: inv_den = 1.0f / den.
    vdivps  ymm12, ymm13, ymm11

    # Exact residuals for reduced lanes.
    vaddps  ymm2, ymm5, ymm8
    vsubps  ymm2, ymm6, ymm2
    vandps  ymm2, ymm2, ymm7            # num_lo
    vsubps  ymm3, ymm9, ymm5
    vsubps  ymm3, ymm6, ymm3
    vandps  ymm3, ymm3, ymm7            # den_lo

    # Octant sign s in ymm8, qf in ymm9.
    vxorps  ymm8, ymm1, ymm4            # flip = x_neg ^ swap
    vandps  ymm8, ymm8, ymm14
    vorps   ymm8, ymm8, ymm13           # s = flip ? -1.0f : +1.0f

    vandps  ymm1, ymm1, [rip + .Lfour_v]
    vblendvps ymm9, ymm1, [rip + .Ltwo_v], ymm4 # q0
    vandps  ymm7, ymm7, ymm8            # dq = red ? s : 0.0f
    vaddps  ymm9, ymm9, ymm7            # qf

    # r = num * inv_den; r_lo = ((num - r*den) + (num_lo - r*den_lo)) * inv_den.
    vmulps  ymm5, ymm10, ymm12          # r
    vfnmadd231ps ymm10, ymm5, ymm11     # rem
    vfnmadd231ps ymm2, ymm5, ymm3       # rem_lo
    vaddps  ymm10, ymm10, ymm2
    vmulps  ymm10, ymm10, ymm12         # r_lo

    # Polynomial in t = r^2, t2 = t^2 (a1..a4).
    vmulps  ymm6, ymm5, ymm5            # t
    vmulps  ymm7, ymm6, ymm6            # t2
    vmovaps ymm2, [rip + .La4_v]
    vmovaps ymm3, [rip + .La3_v]
    vfmadd213ps ymm2, ymm7, [rip + .La2_v]
    vfmadd213ps ymm3, ymm7, [rip + .La1_v]
    vfmadd213ps ymm2, ymm6, ymm3        # poly
    vmulps  ymm6, ymm5, ymm6            # r^3
    vfmadd231ps ymm10, ymm6, ymm2       # at_lo = r^3 * poly + r_lo
    vmulps  ymm10, ymm10, ymm8          # s * at_lo
    vfmadd231ps ymm10, ymm8, ymm5       # s*r + s*at_lo
    vfmadd231ps ymm10, ymm9, [rip + .Lpi4_lo_v]
    vfmadd231ps ymm10, ymm9, [rip + .Lpi4_hi_v]
    vandps  ymm10, ymm10, ymm15         # clear sign
    vorps   ymm0, ymm10, ymm0           # copy sign(y)

    vmovups [rdx], ymm0
    add     rdi, 32
    add     rsi, 32
    add     rdx, 32
    sub     rcx, 8
    cmp     rcx, 8
    jae     .Lvec8

.Ltail:
    test    rcx, rcx
    jz      .Ldone
.Ltail_loop:
    vmovss  xmm0, [rdi]
    vmovss  xmm1, [rsi]
    lea     r10, [rip + .Ltail_ret]
    jmp     .Lscalar
.Ltail_ret:
    vmovss  [rdx], xmm0
    add     rdi, 4
    add     rsi, 4
    add     rdx, 4
    dec     rcx
    jnz     .Ltail_loop

.Ldone:
    vzeroupper
    ret

.Lvec8_slow:
    mov     r11, 8
.Lvec8_sl:
    vmovss  xmm0, [rdi]
    vmovss  xmm1, [rsi]
    lea     r10, [rip + .Lvec8_sr]
    jmp     .Lscalar
.Lvec8_sr:
    vmovss  [rdx], xmm0
    add     rdi, 4
    add     rsi, 4
    add     rdx, 4
    dec     r11
    jnz     .Lvec8_sl
    sub     rcx, 8
    cmp     rcx, 8
    jae     .Lvec8
    jmp     .Ltail

# ---------------------------------------------------------------------------
# Scalar fallback: xmm0 = y, xmm1 = x -> xmm0 = atan2(y, x), returns via jmp r10.
# Preserves rdi, rsi, rdx, rcx, r11, ymm13..ymm15.
# ---------------------------------------------------------------------------
.Lscalar:
    vmovd   eax, xmm0                   # y bits
    vmovd   r8d, xmm1                   # x bits
    mov     r9d, eax
    and     r9d, 0x7fffffff             # ay
    mov     [rsp - 8], rcx
    mov     ecx, r8d
    and     ecx, 0x7fffffff             # ax

    cmp     r9d, 0x7f800000
    ja      .Lsc_nan
    cmp     ecx, 0x7f800000
    ja      .Lsc_nan
    cmp     r9d, 0x7f800000
    je      .Lsc_y_inf
    cmp     ecx, 0x7f800000
    je      .Lsc_x_inf

    # Both finite: promote to float64 (no scaling needed).
    vcvtss2sd xmm0, xmm0, xmm0
    vcvtss2sd xmm1, xmm1, xmm1
    vandpd  xmm2, xmm0, [rip + .Labs_d]
    vandpd  xmm3, xmm1, [rip + .Labs_d]
    vcomisd xmm2, xmm3
    seta    cl                          # swap (0 or 1)
    movzx   ecx, cl
    test    ecx, ecx
    jz      .Lsc_no_swap
    vmovaps xmm4, xmm2                  # u = ay
    vmovaps xmm5, xmm3                  # v = ax
    jmp     .Lsc_chk_zero
.Lsc_no_swap:
    vmovaps xmm4, xmm3                  # u = ax
    vmovaps xmm5, xmm2                  # v = ay
.Lsc_chk_zero:
    vxorpd  xmm6, xmm6, xmm6
    vcomisd xmm4, xmm6
    je      .Lsc_both_zero

    vmulsd  xmm7, xmm4, [rip + .Ltan_pi8_d]
    vcomisd xmm5, xmm7
    jbe     .Lsc_d_nored
    mov     r9d, 1                      # red = 1
    vsubsd  xmm6, xmm5, xmm4
    vaddsd  xmm7, xmm5, xmm4
    vdivsd  xmm5, xmm6, xmm7            # r
    jmp     .Lsc_d_poly
.Lsc_d_nored:
    xor     r9d, r9d
    vdivsd  xmm5, xmm5, xmm4            # r = v / u

.Lsc_d_poly:
    vmulsd  xmm6, xmm5, xmm5            # t = r^2
    vmovsd  xmm2, [rip + .Lda8]
    vfmadd213sd xmm2, xmm6, [rip + .Lda7]
    vfmadd213sd xmm2, xmm6, [rip + .Lda6]
    vfmadd213sd xmm2, xmm6, [rip + .Lda5]
    vfmadd213sd xmm2, xmm6, [rip + .Lda4]
    vfmadd213sd xmm2, xmm6, [rip + .Lda3]
    vfmadd213sd xmm2, xmm6, [rip + .Lda2]
    vfmadd213sd xmm2, xmm6, [rip + .Lda1]
    vmulsd  xmm6, xmm6, xmm5
    vfmadd231sd xmm5, xmm2, xmm6        # atan(r)

    shr     r8d, 31                     # x_neg (0 or 1)
    mov     [rsp - 16], rax             # save y bits
    mov     eax, r8d
    xor     eax, ecx                    # flip = x_neg ^ swap
    test    eax, eax
    jz      .Lsc_d_pos_s
    vxorpd  xmm5, xmm5, [rip + .Lsign_d]
.Lsc_d_pos_s:
    test    ecx, ecx
    jz      .Lsc_q_noswap
    mov     ecx, 2
    jmp     .Lsc_qred
.Lsc_q_noswap:
    lea     ecx, [r8 * 4]               # x_neg ? 4 : 0
.Lsc_qred:
    test    r9d, r9d
    jz      .Lsc_qmul
    test    eax, eax
    jz      .Lsc_qadd1
    dec     ecx
    jmp     .Lsc_qmul
.Lsc_qadd1:
    inc     ecx
.Lsc_qmul:
    test    ecx, ecx
    jz      .Lsc_d_done
    vcvtsi2sd xmm1, xmm1, ecx
    vfmadd231sd xmm5, xmm1, [rip + .Lpi4_d]
.Lsc_d_done:
    vcvtsd2ss xmm0, xmm0, xmm5
    mov     rax, [rsp - 16]
    vmovd   r9d, xmm0
    and     r9d, 0x7fffffff
    and     eax, 0x80000000
    or      r9d, eax
    vmovd   xmm0, r9d
    mov     rcx, [rsp - 8]
    jmp     r10

.Lsc_both_zero:
    test    r8d, r8d
    jns     .Lsc_ret_zero
    vmovss  xmm0, [rip + .Lpi_f]
    vmovd   r9d, xmm0
    and     eax, 0x80000000
    or      r9d, eax
    vmovd   xmm0, r9d
    mov     rcx, [rsp - 8]
    jmp     r10
.Lsc_ret_zero:
    and     eax, 0x80000000
    vmovd   xmm0, eax
    mov     rcx, [rsp - 8]
    jmp     r10

.Lsc_nan:
    vaddss  xmm0, xmm0, xmm1
    mov     rcx, [rsp - 8]
    jmp     r10

.Lsc_y_inf:
    cmp     ecx, 0x7f800000
    je      .Lsc_both_inf
    vmovss  xmm0, [rip + .Lpi2_f]
    jmp     .Lsc_apply_ysign
.Lsc_both_inf:
    test    r8d, r8d
    js      .Lsc_3pi4
    vmovss  xmm0, [rip + .Lpi4_f]
    jmp     .Lsc_apply_ysign
.Lsc_3pi4:
    vmovss  xmm0, [rip + .Lthree_pi4_f]
    jmp     .Lsc_apply_ysign
.Lsc_x_inf:
    test    r8d, r8d
    js      .Lsc_pi
    vxorps  xmm0, xmm0, xmm0
    jmp     .Lsc_apply_ysign
.Lsc_pi:
    vmovss  xmm0, [rip + .Lpi_f]
.Lsc_apply_ysign:
    vmovd   r9d, xmm0
    and     eax, 0x80000000
    or      r9d, eax
    vmovd   xmm0, r9d
    mov     rcx, [rsp - 8]
    jmp     r10

.section .rodata
.p2align 5
.Llo_b_v:       .fill 8, 4, 0x21800000
.Lhi_b_m1_v:    .fill 8, 4, 0x5d7fffff
.Lmax_diff_m1_v:.fill 8, 4, 0x0effffff
.Ltan_pi8_v:    .fill 8, 4, 0x3ed413cd
.Ltwo_v:        .fill 8, 4, 0x40000000
.Lfour_v:       .fill 8, 4, 0x40800000
.La1_v:         .fill 8, 4, 0xbeaaaa2d
.La2_v:         .fill 8, 4, 0x3e4c9349
.La3_v:         .fill 8, 4, 0xbe0e2471
.La4_v:         .fill 8, 4, 0x3da525de
.Lpi4_hi_v:     .fill 8, 4, 0x3f490fdb
.Lpi4_lo_v:     .fill 8, 4, 0xb2bbbd2e
.p2align 2
.Labs_mask:     .long 0x7fffffff
.Lsign_bit:     .long 0x80000000
.Lone:          .long 0x3f800000
.Lpi_f:         .long 0x40490fdb
.Lpi2_f:        .long 0x3fc90fdb
.Lpi4_f:        .long 0x3f490fdb
.Lthree_pi4_f:  .long 0x4016cbe4
.p2align 4
.Labs_d:        .quad 0x7fffffffffffffff, 0
.Lsign_d:       .quad 0x8000000000000000, 0
.Ltan_pi8_d:    .quad 0x3fda827999fcef32
.Lpi4_d:        .quad 0x3fe921fb54442d18
.Lda8:          .quad 0x3fb0010010010010
.Lda7:          .quad 0xbfb1111111111111
.Lda6:          .quad 0x3fb3b13b13b13b14
.Lda5:          .quad 0xbfb745d1745d1746
.Lda4:          .quad 0x3fbc71c71c71c71c
.Lda3:          .quad 0xbfc2492492492492
.Lda2:          .quad 0x3fc999999999999a
.Lda1:          .quad 0xbfd5555555555555

.section .note.GNU-stack,"",@progbits
