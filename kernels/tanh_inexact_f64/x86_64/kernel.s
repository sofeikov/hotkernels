.intel_syntax noprefix
# void tanh_inexact_f64(const double *x, double *out, size_t n);
#
# rdi = x, rsi = out, rdx = n. out[i] = tanh(x[i]) within 1 ULP.
#
# Clean-room table-free IEEE-754 double-precision hyperbolic tangent with
# pre-FP integer masking (zero flags on sNaN and subnormals):
#   - small [2^-28, 0.75):  a + a^3 * P5(a^2) / Q5(a^2)  (Pade [5/5])
#   - med   [0.75, 19.062): 1 - 2 / (exp(2*a) + 1)       (deg-13 exp)
# Out may alias x exactly.

.text
.globl tanh_inexact_f64
.type tanh_inexact_f64, @function
.p2align 4
tanh_inexact_f64:
    vbroadcastsd ymm15, [rip + .Labs_mask]
    vbroadcastsd ymm14, [rip + .Lsign_bit]
    vbroadcastsd ymm13, [rip + .Lone]
    vbroadcastsd ymm12, [rip + .Ltwo]

    cmp     rdx, 4
    jb      .Ltail

.p2align 4
.Lvec4:
    vmovupd  ymm0, [rdi]                    # orig x
    vandpd   ymm1, ymm0, ymm14              # sign
    vandpd   ymm2, ymm0, ymm15              # |x|

    # Classify in integer registers BEFORE any FP instruction.
    vpcmpgtq ymm3, ymm2, [rip + .Linf_v]    # is_nan
    vbroadcastsd ymm4, [rip + .Ltiny_b]
    vpcmpgtq ymm4, ymm4, ymm2               # tiny (|x| < 2^-28)
    vpcmpgtq ymm5, ymm2, [rip + .Lsat_m1]   # sat (|x| >= SAT_B, incl inf/NaN)
    vpcmpgtq ymm6, ymm2, [rip + .Lsw_m1]    # is_med (|x| >= 0.75)

    vpor     ymm7, ymm4, ymm5
    vandnpd  ymm2, ymm7, ymm2               # safe a in [0, SAT_B)

    vpor     ymm8, ymm3, ymm7
    vptest   ymm8, ymm8
    jnz      .Lvec4_both
    vmovmskpd eax, ymm6
    test     eax, eax
    jz       .Lvec4_small_only
    cmp      eax, 15
    je       .Lvec4_med_only

.Lvec4_both:
    # --- Small path: Pade [5/5] rational a + a^3 * P5(a^2) / Q5(a^2)
    vmulpd       ymm7, ymm2, ymm2           # t = a^2
    vbroadcastsd ymm8,  [rip + .Lp5]
    vbroadcastsd ymm9,  [rip + .Lq5]
    vfmadd213pd  ymm8, ymm7, [rip + .Lp4_v]
    vfmadd213pd  ymm9, ymm7, [rip + .Lq4_v]
    vfmadd213pd  ymm8, ymm7, [rip + .Lp3_v]
    vfmadd213pd  ymm9, ymm7, [rip + .Lq3_v]
    vfmadd213pd  ymm8, ymm7, [rip + .Lp2_v]
    vfmadd213pd  ymm9, ymm7, [rip + .Lq2_v]
    vfmadd213pd  ymm8, ymm7, [rip + .Lp1_v]
    vfmadd213pd  ymm9, ymm7, [rip + .Lq1_v]
    vfmadd213pd  ymm8, ymm7, [rip + .Lp0_v]
    vfmadd213pd  ymm9, ymm7, ymm13          # Q(t)
    vdivpd       ymm8, ymm8, ymm9
    vmulpd       ymm7, ymm2, ymm7           # a^3
    vfmadd213pd  ymm7, ymm8, ymm2           # res_small in ymm7

    # --- Medium path: deg-13 exp(2*a) + 1 - 2/(ex + 1)
    vaddpd       ymm2, ymm2, ymm2           # z = 2*a
    vbroadcastsd ymm9, [rip + .Lmagic_bias]
    vmovapd      ymm8, ymm9
    vfmadd231pd  ymm8, ymm2, [rip + .Linv_ln2_v]
    vsubpd       ymm9, ymm8, ymm9           # k
    vpsllq       ymm8, ymm8, 52             # scale = 2^k
    vfnmadd231pd ymm2, ymm9, [rip + .Lln2_hi_v]
    vfnmadd231pd ymm2, ymm9, [rip + .Lln2_lo_v] # r
    vmulpd       ymm9, ymm2, ymm2           # r2

    vbroadcastsd ymm10, [rip + .Le12]
    vfmadd213pd  ymm10, ymm9, [rip + .Le10_v]
    vfmadd213pd  ymm10, ymm9, [rip + .Le8_v]
    vfmadd213pd  ymm10, ymm9, [rip + .Le6_v]
    vfmadd213pd  ymm10, ymm9, [rip + .Le4_v]
    vfmadd213pd  ymm10, ymm9, [rip + .Le2_v] # even

    vbroadcastsd ymm11, [rip + .Le13]
    vfmadd213pd  ymm11, ymm9, [rip + .Le11_v]
    vfmadd213pd  ymm11, ymm9, [rip + .Le9_v]
    vfmadd213pd  ymm11, ymm9, [rip + .Le7_v]
    vfmadd213pd  ymm11, ymm9, [rip + .Le5_v]
    vfmadd213pd  ymm11, ymm9, [rip + .Le3_v] # odd

    vfmadd231pd  ymm10, ymm11, ymm2         # p
    vaddpd       ymm11, ymm13, ymm2         # sh
    vsubpd       ymm15, ymm13, ymm11
    vaddpd       ymm15, ymm15, ymm2         # sl
    vfmadd231pd  ymm15, ymm9, ymm10
    vaddpd       ymm11, ymm11, ymm15        # exp(r)
    vmulpd       ymm11, ymm11, ymm8         # exp(2*a)
    vaddpd       ymm11, ymm11, ymm13        # exp(2*a) + 1
    vdivpd       ymm11, ymm12, ymm11        # 2 / (exp(2*a) + 1)
    vsubpd       ymm11, ymm13, ymm11        # res_med in ymm11
    vbroadcastsd ymm15, [rip + .Labs_mask]

    vblendvpd    ymm7, ymm7, ymm11, ymm6
    vblendvpd    ymm7, ymm7, ymm13, ymm5
    vorpd        ymm7, ymm7, ymm1
    vblendvpd    ymm7, ymm7, ymm0, ymm4
    vorpd        ymm0, ymm0, [rip + .Lqnan_v]
    vblendvpd    ymm7, ymm7, ymm0, ymm3

    vmovupd  [rsi], ymm7
    add      rdi, 32
    add      rsi, 32
    sub      rdx, 4
    cmp      rdx, 4
    jae      .Lvec4
    jmp      .Ltail

.Lvec4_small_only:
    vmulpd       ymm7, ymm2, ymm2
    vbroadcastsd ymm8,  [rip + .Lp5]
    vbroadcastsd ymm9,  [rip + .Lq5]
    vfmadd213pd  ymm8, ymm7, [rip + .Lp4_v]
    vfmadd213pd  ymm9, ymm7, [rip + .Lq4_v]
    vfmadd213pd  ymm8, ymm7, [rip + .Lp3_v]
    vfmadd213pd  ymm9, ymm7, [rip + .Lq3_v]
    vfmadd213pd  ymm8, ymm7, [rip + .Lp2_v]
    vfmadd213pd  ymm9, ymm7, [rip + .Lq2_v]
    vfmadd213pd  ymm8, ymm7, [rip + .Lp1_v]
    vfmadd213pd  ymm9, ymm7, [rip + .Lq1_v]
    vfmadd213pd  ymm8, ymm7, [rip + .Lp0_v]
    vfmadd213pd  ymm9, ymm7, ymm13
    vdivpd       ymm8, ymm8, ymm9
    vmulpd       ymm7, ymm2, ymm7
    vfmadd213pd  ymm7, ymm8, ymm2
    vorpd        ymm7, ymm7, ymm1
    vmovupd  [rsi], ymm7
    add      rdi, 32
    add      rsi, 32
    sub      rdx, 4
    cmp      rdx, 4
    jae      .Lvec4
    jmp      .Ltail

.Lvec4_med_only:
    vaddpd       ymm2, ymm2, ymm2
    vbroadcastsd ymm9, [rip + .Lmagic_bias]
    vmovapd      ymm8, ymm9
    vfmadd231pd  ymm8, ymm2, [rip + .Linv_ln2_v]
    vsubpd       ymm9, ymm8, ymm9
    vpsllq       ymm8, ymm8, 52
    vfnmadd231pd ymm2, ymm9, [rip + .Lln2_hi_v]
    vfnmadd231pd ymm2, ymm9, [rip + .Lln2_lo_v]
    vmulpd       ymm9, ymm2, ymm2
    vbroadcastsd ymm10, [rip + .Le12]
    vfmadd213pd  ymm10, ymm9, [rip + .Le10_v]
    vfmadd213pd  ymm10, ymm9, [rip + .Le8_v]
    vfmadd213pd  ymm10, ymm9, [rip + .Le6_v]
    vfmadd213pd  ymm10, ymm9, [rip + .Le4_v]
    vfmadd213pd  ymm10, ymm9, [rip + .Le2_v]
    vbroadcastsd ymm11, [rip + .Le13]
    vfmadd213pd  ymm11, ymm9, [rip + .Le11_v]
    vfmadd213pd  ymm11, ymm9, [rip + .Le9_v]
    vfmadd213pd  ymm11, ymm9, [rip + .Le7_v]
    vfmadd213pd  ymm11, ymm9, [rip + .Le5_v]
    vfmadd213pd  ymm11, ymm9, [rip + .Le3_v]
    vfmadd231pd  ymm10, ymm11, ymm2
    vaddpd       ymm11, ymm13, ymm2
    vsubpd       ymm15, ymm13, ymm11
    vaddpd       ymm15, ymm15, ymm2
    vfmadd231pd  ymm15, ymm9, ymm10
    vaddpd       ymm11, ymm11, ymm15
    vmulpd       ymm11, ymm11, ymm8
    vaddpd       ymm11, ymm11, ymm13
    vdivpd       ymm11, ymm12, ymm11
    vsubpd       ymm11, ymm13, ymm11
    vorpd        ymm11, ymm11, ymm1
    vmovupd  [rsi], ymm11
    vbroadcastsd ymm15, [rip + .Labs_mask]
    add      rdi, 32
    add      rsi, 32
    sub      rdx, 4
    cmp      rdx, 4
    jae      .Lvec4

.Ltail:
    test    rdx, rdx
    jz      .Ldone
.Ltail_loop:
    vmovsd  xmm0, [rdi]
    vandpd  xmm1, xmm0, xmm14
    vandpd  xmm2, xmm0, xmm15

    vpcmpgtq xmm3, xmm2, [rip + .Linf_v]
    vmovsd   xmm4, [rip + .Ltiny_b]
    vpcmpgtq xmm4, xmm4, xmm2
    vpcmpgtq xmm5, xmm2, [rip + .Lsat_m1]
    vpcmpgtq xmm6, xmm2, [rip + .Lsw_m1]

    vpor     xmm7, xmm4, xmm5
    vandnpd  xmm2, xmm7, xmm2

    vmulsd   xmm7, xmm2, xmm2
    vmovsd   xmm8, [rip + .Lp5]
    vmovsd   xmm9, [rip + .Lq5]
    vfmadd213sd xmm8, xmm7, [rip + .Lp4_v]
    vfmadd213sd xmm9, xmm7, [rip + .Lq4_v]
    vfmadd213sd xmm8, xmm7, [rip + .Lp3_v]
    vfmadd213sd xmm9, xmm7, [rip + .Lq3_v]
    vfmadd213sd xmm8, xmm7, [rip + .Lp2_v]
    vfmadd213sd xmm9, xmm7, [rip + .Lq2_v]
    vfmadd213sd xmm8, xmm7, [rip + .Lp1_v]
    vfmadd213sd xmm9, xmm7, [rip + .Lq1_v]
    vfmadd213sd xmm8, xmm7, [rip + .Lp0_v]
    vfmadd213sd xmm9, xmm7, xmm13
    vdivsd   xmm8, xmm8, xmm9
    vmulsd   xmm7, xmm2, xmm7
    vfmadd213sd xmm7, xmm8, xmm2

    vaddsd   xmm2, xmm2, xmm2
    vmovsd   xmm9, [rip + .Lmagic_bias]
    vmovapd  xmm8, xmm9
    vfmadd231sd xmm8, xmm2, [rip + .Linv_ln2_v]
    vsubsd   xmm9, xmm8, xmm9
    vpsllq   xmm8, xmm8, 52
    vfnmadd231sd xmm2, xmm9, [rip + .Lln2_hi_v]
    vfnmadd231sd xmm2, xmm9, [rip + .Lln2_lo_v]
    vmulsd   xmm9, xmm2, xmm2
    vmovsd   xmm10, [rip + .Le12]
    vfmadd213sd xmm10, xmm9, [rip + .Le10_v]
    vfmadd213sd xmm10, xmm9, [rip + .Le8_v]
    vfmadd213sd xmm10, xmm9, [rip + .Le6_v]
    vfmadd213sd xmm10, xmm9, [rip + .Le4_v]
    vfmadd213sd xmm10, xmm9, [rip + .Le2_v]
    vmovsd   xmm11, [rip + .Le13]
    vfmadd213sd xmm11, xmm9, [rip + .Le11_v]
    vfmadd213sd xmm11, xmm9, [rip + .Le9_v]
    vfmadd213sd xmm11, xmm9, [rip + .Le7_v]
    vfmadd213sd xmm11, xmm9, [rip + .Le5_v]
    vfmadd213sd xmm11, xmm9, [rip + .Le3_v]
    vfmadd231sd xmm10, xmm11, xmm2
    vaddsd   xmm11, xmm13, xmm2
    vsubsd   xmm15, xmm13, xmm11
    vaddsd   xmm15, xmm15, xmm2
    vfmadd231sd xmm15, xmm9, xmm10
    vaddsd   xmm11, xmm11, xmm15
    vmulsd   xmm11, xmm11, xmm8
    vaddsd   xmm11, xmm11, xmm13
    vdivsd   xmm11, xmm12, xmm11
    vsubsd   xmm11, xmm13, xmm11
    vmovsd   xmm15, [rip + .Labs_mask]

    vblendvpd xmm7, xmm7, xmm11, xmm6
    vblendvpd xmm7, xmm7, xmm13, xmm5
    vorpd     xmm7, xmm7, xmm1
    vblendvpd xmm7, xmm7, xmm0, xmm4
    vorpd     xmm0, xmm0, [rip + .Lqnan_v]
    vblendvpd xmm7, xmm7, xmm0, xmm3

    vmovsd  [rsi], xmm7
    add     rdi, 8
    add     rsi, 8
    dec     rdx
    jnz     .Ltail_loop

.Ldone:
    vzeroupper
    ret

.section .rodata
.p2align 5
.Linf_v:     .quad 0x7ff0000000000000, 0x7ff0000000000000, 0x7ff0000000000000, 0x7ff0000000000000
.Lsat_m1:    .quad 0x40330fc1931f09c9, 0x40330fc1931f09c9, 0x40330fc1931f09c9, 0x40330fc1931f09c9
.Lsw_m1:     .quad 0x3fe7ffffffffffff, 0x3fe7ffffffffffff, 0x3fe7ffffffffffff, 0x3fe7ffffffffffff
.Lqnan_v:    .quad 0x0008000000000000, 0x0008000000000000, 0x0008000000000000, 0x0008000000000000
.Lp0_v:      .quad 0xbfd5555555555555, 0xbfd5555555555555, 0xbfd5555555555555, 0xbfd5555555555555
.Lp1_v:      .quad 0xbf9a7cf9c57dfccf, 0xbf9a7cf9c57dfccf, 0xbf9a7cf9c57dfccf, 0xbf9a7cf9c57dfccf
.Lp2_v:      .quad 0xbf418b0bdf9ff546, 0xbf418b0bdf9ff546, 0xbf418b0bdf9ff546, 0xbf418b0bdf9ff546
.Lp3_v:      .quad 0xbecf15d1abafa523, 0xbecf15d1abafa523, 0xbecf15d1abafa523, 0xbecf15d1abafa523
.Lp4_v:      .quad 0xbe3ee5ed48b22a94, 0xbe3ee5ed48b22a94, 0xbe3ee5ed48b22a94, 0xbe3ee5ed48b22a94
.Lq1_v:      .quad 0x3fde91086ea13900, 0x3fde91086ea13900, 0x3fde91086ea13900, 0x3fde91086ea13900
.Lq2_v:      .quad 0x3f9f7ae26e67a8c1, 0x3f9f7ae26e67a8c1, 0x3f9f7ae26e67a8c1, 0x3f9f7ae26e67a8c1
.Lq3_v:      .quad 0x3f4358b54dfb2355, 0x3f4358b54dfb2355, 0x3f4358b54dfb2355, 0x3f4358b54dfb2355
.Lq4_v:      .quad 0x3ed0670f107dc801, 0x3ed0670f107dc801, 0x3ed0670f107dc801, 0x3ed0670f107dc801
.Linv_ln2_v: .quad 0x3ff71547652b82fe, 0x3ff71547652b82fe, 0x3ff71547652b82fe, 0x3ff71547652b82fe
.Lln2_hi_v:  .quad 0x3fe62e42fefa3000, 0x3fe62e42fefa3000, 0x3fe62e42fefa3000, 0x3fe62e42fefa3000
.Lln2_lo_v:  .quad 0x3d53de6af278ece6, 0x3d53de6af278ece6, 0x3d53de6af278ece6, 0x3d53de6af278ece6
.Le2_v:      .quad 0x3fe0000000000000, 0x3fe0000000000000, 0x3fe0000000000000, 0x3fe0000000000000
.Le3_v:      .quad 0x3fc5555555555555, 0x3fc5555555555555, 0x3fc5555555555555, 0x3fc5555555555555
.Le4_v:      .quad 0x3fa5555555555555, 0x3fa5555555555555, 0x3fa5555555555555, 0x3fa5555555555555
.Le5_v:      .quad 0x3f81111111111111, 0x3f81111111111111, 0x3f81111111111111, 0x3f81111111111111
.Le6_v:      .quad 0x3f56c16c16c16c17, 0x3f56c16c16c16c17, 0x3f56c16c16c16c17, 0x3f56c16c16c16c17
.Le7_v:      .quad 0x3f2a01a01a01a01a, 0x3f2a01a01a01a01a, 0x3f2a01a01a01a01a, 0x3f2a01a01a01a01a
.Le8_v:      .quad 0x3efa01a01a01a01a, 0x3efa01a01a01a01a, 0x3efa01a01a01a01a, 0x3efa01a01a01a01a
.Le9_v:      .quad 0x3ec71de3a556c734, 0x3ec71de3a556c734, 0x3ec71de3a556c734, 0x3ec71de3a556c734
.Le10_v:     .quad 0x3e927e4fb7789f5c, 0x3e927e4fb7789f5c, 0x3e927e4fb7789f5c, 0x3e927e4fb7789f5c
.Le11_v:     .quad 0x3e5ae64567f544e4, 0x3e5ae64567f544e4, 0x3e5ae64567f544e4, 0x3e5ae64567f544e4
.Labs_mask:   .quad 0x7fffffffffffffff
.Lsign_bit:   .quad 0x8000000000000000
.Ltiny_b:     .quad 0x3e30000000000000
.Lone:        .quad 0x3ff0000000000000
.Ltwo:        .quad 0x4000000000000000
.Lmagic_bias: .quad 0x43380000000003ff
.Lp5:         .quad 0xbd2af8e50a449197
.Lq5:         .quad 0x3e3f84201c11e3c0
.Le12:        .quad 0x3e21eed8eff8d898
.Le13:        .quad 0x3de6124613a86d09

.section .note.GNU-stack,"",@progbits
