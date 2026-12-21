.intel_syntax noprefix
# void erf_inexact_f64(const double *x, double *out, size_t n);
#
# rdi = x, rsi = out, rdx = n. out[i] = erf(x[i]) within 6 ULP of scipy.special.erf.
#
# Clean-room IEEE-754 double-precision error function with pre-FP integer masking
# (zero flags on sNaN):
#   - small [2^-28, 1.0): deg-11 minimax polynomial in a^2
#   - tail  [1.0, 5.922): 1 - exp(-a^2) * P6(a) / Q7(a) with TwoProd + deg-12 exp
# Out may alias x exactly.

.text
.globl erf_inexact_f64
.type erf_inexact_f64, @function
.p2align 4
erf_inexact_f64:
    vbroadcastsd ymm15, [rip + .Labs_mask]
    vbroadcastsd ymm14, [rip + .Lsign_bit]
    vbroadcastsd ymm13, [rip + .Lone]

    cmp     rdx, 4
    jb      .Ltail

.p2align 4
.Lvec4:
    vmovupd  ymm0, [rdi]                    # orig x
    vandpd   ymm1, ymm0, ymm14              # sign
    vandpd   ymm2, ymm0, ymm15              # |x|

    vpcmpgtq ymm3, ymm2, [rip + .Linf_v]    # is_nan
    vbroadcastsd ymm4, [rip + .Ltiny_b]
    vpcmpgtq ymm4, ymm4, ymm2               # tiny (|x| < 2^-28)
    vpcmpgtq ymm5, ymm2, [rip + .Lsat_m1]   # sat (|x| >= SAT_B, incl inf/NaN)
    vpcmpgtq ymm6, ymm2, [rip + .Lone_m1]   # is_tail (|x| >= 1.0)

    vpor     ymm7, ymm4, ymm5
    vandnpd  ymm2, ymm7, ymm2               # safe a in [0, SAT_B)

    vpor     ymm8, ymm3, ymm7
    vptest   ymm8, ymm8
    jnz      .Lvec4_both
    vmovmskpd eax, ymm6
    test     eax, eax
    jz       .Lvec4_small_only
    cmp      eax, 15
    je       .Lvec4_tail_only

.Lvec4_both:
    # --- Small path -> ymm7
    vmulpd       ymm8, ymm2, ymm2           # t = a^2
    vbroadcastsd ymm9, [rip + .Ls11]
    vfmadd213pd  ymm9, ymm8, [rip + .Ls10_v]
    vfmadd213pd  ymm9, ymm8, [rip + .Ls9_v]
    vfmadd213pd  ymm9, ymm8, [rip + .Ls8_v]
    vfmadd213pd  ymm9, ymm8, [rip + .Ls7_v]
    vfmadd213pd  ymm9, ymm8, [rip + .Ls6_v]
    vfmadd213pd  ymm9, ymm8, [rip + .Ls5_v]
    vfmadd213pd  ymm9, ymm8, [rip + .Ls4_v]
    vfmadd213pd  ymm9, ymm8, [rip + .Ls3_v]
    vfmadd213pd  ymm9, ymm8, [rip + .Ls2_v]
    vfmadd213pd  ymm9, ymm8, [rip + .Ls1_v]
    vfmadd213pd  ymm9, ymm8, [rip + .Ls0_v]
    vmulpd       ymm8, ymm2, ymm8           # a^3
    vmulpd       ymm7, ymm2, [rip + .Lc0_lo_v]
    vfmadd231pd  ymm7, ymm8, ymm9
    vfmadd231pd  ymm7, ymm2, [rip + .Lc0_hi_v] # res_small

    # --- Tail path -> ymm11
    vbroadcastsd ymm8, [rip + .Lp6]
    vbroadcastsd ymm9, [rip + .Lq7]
    vfmadd213pd  ymm8, ymm2, [rip + .Lp5_v]
    vfmadd213pd  ymm9, ymm2, [rip + .Lq6_v]
    vfmadd213pd  ymm8, ymm2, [rip + .Lp4_v]
    vfmadd213pd  ymm9, ymm2, [rip + .Lq5_v]
    vfmadd213pd  ymm8, ymm2, [rip + .Lp3_v]
    vfmadd213pd  ymm9, ymm2, [rip + .Lq4_v]
    vfmadd213pd  ymm8, ymm2, [rip + .Lp2_v]
    vfmadd213pd  ymm9, ymm2, [rip + .Lq3_v]
    vfmadd213pd  ymm8, ymm2, [rip + .Lp1_v]
    vfmadd213pd  ymm9, ymm2, [rip + .Lq2_v]
    vfmadd213pd  ymm8, ymm2, [rip + .Lp0_v]
    vfmadd213pd  ymm9, ymm2, [rip + .Lq1_v]
    vfmadd213pd  ymm9, ymm2, ymm13          # Q(a)
    vdivpd       ymm11, ymm8, ymm9          # erfcx(a)

    # Exact TwoProd(a, a): s_hi = a*a, s_lo = fma(a, a, -s_hi)
    vmulpd       ymm8, ymm2, ymm2
    vxorpd       ymm9, ymm8, ymm14          # -s_hi
    vfmadd231pd  ymm9, ymm2, ymm2           # s_lo
    vxorpd       ymm2, ymm8, ymm14          # z = -s_hi

    vbroadcastsd ymm10, [rip + .Lmagic_bias]
    vmovapd      ymm8, ymm10
    vfmadd231pd  ymm8, ymm2, [rip + .Linv_ln2_v]
    vsubpd       ymm10, ymm8, ymm10         # k
    vpsllq       ymm8, ymm8, 52             # scale = 2^k
    vfnmadd231pd ymm2, ymm10, [rip + .Lln2_hi_v]
    vfnmadd231pd ymm2, ymm10, [rip + .Lln2_lo_v]
    vsubpd       ymm2, ymm2, ymm9           # r = r - s_lo
    vmulpd       ymm9, ymm2, ymm2           # r2

    vbroadcastsd ymm10, [rip + .Le12]
    vfmadd213pd  ymm10, ymm9, [rip + .Le10_v]
    vfmadd213pd  ymm10, ymm9, [rip + .Le8_v]
    vfmadd213pd  ymm10, ymm9, [rip + .Le6_v]
    vfmadd213pd  ymm10, ymm9, [rip + .Le4_v]
    vfmadd213pd  ymm10, ymm9, [rip + .Le2_v] # even

    vbroadcastsd ymm12, [rip + .Le11]
    vfmadd213pd  ymm12, ymm9, [rip + .Le9_v]
    vfmadd213pd  ymm12, ymm9, [rip + .Le7_v]
    vfmadd213pd  ymm12, ymm9, [rip + .Le5_v]
    vfmadd213pd  ymm12, ymm9, [rip + .Le3_v] # odd

    vfmadd231pd  ymm10, ymm12, ymm2         # p
    vaddpd       ymm12, ymm13, ymm2         # sh
    vsubpd       ymm15, ymm13, ymm12
    vaddpd       ymm15, ymm15, ymm2         # sl
    vfmadd231pd  ymm15, ymm9, ymm10
    vaddpd       ymm12, ymm12, ymm15        # exp(r)
    vmulpd       ymm12, ymm12, ymm8         # exp(-a^2)
    vmovapd      ymm8, ymm13
    vfnmadd231pd ymm8, ymm12, ymm11         # res_tail = 1 - exp(-a^2)*erfcx(a)
    vbroadcastsd ymm15, [rip + .Labs_mask]

    vblendvpd    ymm7, ymm7, ymm8, ymm6
    vblendvpd    ymm7, ymm7, ymm13, ymm5
    vorpd        ymm7, ymm7, ymm1
    vmulpd       ymm8, ymm0, [rip + .Lc0_hi_v]
    vblendvpd    ymm7, ymm7, ymm8, ymm4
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
    vmulpd       ymm8, ymm2, ymm2
    vbroadcastsd ymm9, [rip + .Ls11]
    vfmadd213pd  ymm9, ymm8, [rip + .Ls10_v]
    vfmadd213pd  ymm9, ymm8, [rip + .Ls9_v]
    vfmadd213pd  ymm9, ymm8, [rip + .Ls8_v]
    vfmadd213pd  ymm9, ymm8, [rip + .Ls7_v]
    vfmadd213pd  ymm9, ymm8, [rip + .Ls6_v]
    vfmadd213pd  ymm9, ymm8, [rip + .Ls5_v]
    vfmadd213pd  ymm9, ymm8, [rip + .Ls4_v]
    vfmadd213pd  ymm9, ymm8, [rip + .Ls3_v]
    vfmadd213pd  ymm9, ymm8, [rip + .Ls2_v]
    vfmadd213pd  ymm9, ymm8, [rip + .Ls1_v]
    vfmadd213pd  ymm9, ymm8, [rip + .Ls0_v]
    vmulpd       ymm8, ymm2, ymm8
    vmulpd       ymm7, ymm2, [rip + .Lc0_lo_v]
    vfmadd231pd  ymm7, ymm8, ymm9
    vfmadd231pd  ymm7, ymm2, [rip + .Lc0_hi_v]
    vorpd        ymm7, ymm7, ymm1
    vmovupd  [rsi], ymm7
    add      rdi, 32
    add      rsi, 32
    sub      rdx, 4
    cmp      rdx, 4
    jae      .Lvec4
    jmp      .Ltail

.Lvec4_tail_only:
    vbroadcastsd ymm8, [rip + .Lp6]
    vbroadcastsd ymm9, [rip + .Lq7]
    vfmadd213pd  ymm8, ymm2, [rip + .Lp5_v]
    vfmadd213pd  ymm9, ymm2, [rip + .Lq6_v]
    vfmadd213pd  ymm8, ymm2, [rip + .Lp4_v]
    vfmadd213pd  ymm9, ymm2, [rip + .Lq5_v]
    vfmadd213pd  ymm8, ymm2, [rip + .Lp3_v]
    vfmadd213pd  ymm9, ymm2, [rip + .Lq4_v]
    vfmadd213pd  ymm8, ymm2, [rip + .Lp2_v]
    vfmadd213pd  ymm9, ymm2, [rip + .Lq3_v]
    vfmadd213pd  ymm8, ymm2, [rip + .Lp1_v]
    vfmadd213pd  ymm9, ymm2, [rip + .Lq2_v]
    vfmadd213pd  ymm8, ymm2, [rip + .Lp0_v]
    vfmadd213pd  ymm9, ymm2, [rip + .Lq1_v]
    vfmadd213pd  ymm9, ymm2, ymm13
    vdivpd       ymm11, ymm8, ymm9
    vmulpd       ymm8, ymm2, ymm2
    vxorpd       ymm9, ymm8, ymm14
    vfmadd231pd  ymm9, ymm2, ymm2
    vxorpd       ymm2, ymm8, ymm14
    vbroadcastsd ymm10, [rip + .Lmagic_bias]
    vmovapd      ymm8, ymm10
    vfmadd231pd  ymm8, ymm2, [rip + .Linv_ln2_v]
    vsubpd       ymm10, ymm8, ymm10
    vpsllq       ymm8, ymm8, 52
    vfnmadd231pd ymm2, ymm10, [rip + .Lln2_hi_v]
    vfnmadd231pd ymm2, ymm10, [rip + .Lln2_lo_v]
    vsubpd       ymm2, ymm2, ymm9
    vmulpd       ymm9, ymm2, ymm2
    vbroadcastsd ymm10, [rip + .Le12]
    vfmadd213pd  ymm10, ymm9, [rip + .Le10_v]
    vfmadd213pd  ymm10, ymm9, [rip + .Le8_v]
    vfmadd213pd  ymm10, ymm9, [rip + .Le6_v]
    vfmadd213pd  ymm10, ymm9, [rip + .Le4_v]
    vfmadd213pd  ymm10, ymm9, [rip + .Le2_v]
    vbroadcastsd ymm12, [rip + .Le11]
    vfmadd213pd  ymm12, ymm9, [rip + .Le9_v]
    vfmadd213pd  ymm12, ymm9, [rip + .Le7_v]
    vfmadd213pd  ymm12, ymm9, [rip + .Le5_v]
    vfmadd213pd  ymm12, ymm9, [rip + .Le3_v]
    vfmadd231pd  ymm10, ymm12, ymm2
    vaddpd       ymm12, ymm13, ymm2
    vsubpd       ymm15, ymm13, ymm12
    vaddpd       ymm15, ymm15, ymm2
    vfmadd231pd  ymm15, ymm9, ymm10
    vaddpd       ymm12, ymm12, ymm15
    vmulpd       ymm12, ymm12, ymm8
    vmovapd      ymm8, ymm13
    vfnmadd231pd ymm8, ymm12, ymm11
    vorpd        ymm8, ymm8, ymm1
    vbroadcastsd ymm15, [rip + .Labs_mask]
    vmovupd  [rsi], ymm8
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
    vpcmpgtq xmm6, xmm2, [rip + .Lone_m1]

    vpor     xmm7, xmm4, xmm5
    vandnpd  xmm2, xmm7, xmm2

    vmulsd   xmm8, xmm2, xmm2
    vmovsd   xmm9, [rip + .Ls11]
    vfmadd213sd xmm9, xmm8, [rip + .Ls10_v]
    vfmadd213sd xmm9, xmm8, [rip + .Ls9_v]
    vfmadd213sd xmm9, xmm8, [rip + .Ls8_v]
    vfmadd213sd xmm9, xmm8, [rip + .Ls7_v]
    vfmadd213sd xmm9, xmm8, [rip + .Ls6_v]
    vfmadd213sd xmm9, xmm8, [rip + .Ls5_v]
    vfmadd213sd xmm9, xmm8, [rip + .Ls4_v]
    vfmadd213sd xmm9, xmm8, [rip + .Ls3_v]
    vfmadd213sd xmm9, xmm8, [rip + .Ls2_v]
    vfmadd213sd xmm9, xmm8, [rip + .Ls1_v]
    vfmadd213sd xmm9, xmm8, [rip + .Ls0_v]
    vmulsd   xmm8, xmm2, xmm8
    vmulsd   xmm7, xmm2, [rip + .Lc0_lo_v]
    vfmadd231sd xmm7, xmm8, xmm9
    vfmadd231sd xmm7, xmm2, [rip + .Lc0_hi_v]

    vmovsd   xmm8, [rip + .Lp6]
    vmovsd   xmm9, [rip + .Lq7]
    vfmadd213sd xmm8, xmm2, [rip + .Lp5_v]
    vfmadd213sd xmm9, xmm2, [rip + .Lq6_v]
    vfmadd213sd xmm8, xmm2, [rip + .Lp4_v]
    vfmadd213sd xmm9, xmm2, [rip + .Lq5_v]
    vfmadd213sd xmm8, xmm2, [rip + .Lp3_v]
    vfmadd213sd xmm9, xmm2, [rip + .Lq4_v]
    vfmadd213sd xmm8, xmm2, [rip + .Lp2_v]
    vfmadd213sd xmm9, xmm2, [rip + .Lq3_v]
    vfmadd213sd xmm8, xmm2, [rip + .Lp1_v]
    vfmadd213sd xmm9, xmm2, [rip + .Lq2_v]
    vfmadd213sd xmm8, xmm2, [rip + .Lp0_v]
    vfmadd213sd xmm9, xmm2, [rip + .Lq1_v]
    vfmadd213sd xmm9, xmm2, xmm13
    vdivsd   xmm11, xmm8, xmm9
    vmulsd   xmm8, xmm2, xmm2
    vxorpd   xmm9, xmm8, xmm14
    vfmadd231sd xmm9, xmm2, xmm2
    vxorpd   xmm2, xmm8, xmm14
    vmovsd   xmm10, [rip + .Lmagic_bias]
    vmovapd  xmm8, xmm10
    vfmadd231sd xmm8, xmm2, [rip + .Linv_ln2_v]
    vsubsd   xmm10, xmm8, xmm10
    vpsllq   xmm8, xmm8, 52
    vfnmadd231sd xmm2, xmm10, [rip + .Lln2_hi_v]
    vfnmadd231sd xmm2, xmm10, [rip + .Lln2_lo_v]
    vsubsd   xmm2, xmm2, xmm9
    vmulsd   xmm9, xmm2, xmm2
    vmovsd   xmm10, [rip + .Le12]
    vfmadd213sd xmm10, xmm9, [rip + .Le10_v]
    vfmadd213sd xmm10, xmm9, [rip + .Le8_v]
    vfmadd213sd xmm10, xmm9, [rip + .Le6_v]
    vfmadd213sd xmm10, xmm9, [rip + .Le4_v]
    vfmadd213sd xmm10, xmm9, [rip + .Le2_v]
    vmovsd   xmm12, [rip + .Le11]
    vfmadd213sd xmm12, xmm9, [rip + .Le9_v]
    vfmadd213sd xmm12, xmm9, [rip + .Le7_v]
    vfmadd213sd xmm12, xmm9, [rip + .Le5_v]
    vfmadd213sd xmm12, xmm9, [rip + .Le3_v]
    vfmadd231sd xmm10, xmm12, xmm2
    vaddsd   xmm12, xmm13, xmm2
    vsubsd   xmm15, xmm13, xmm12
    vaddsd   xmm15, xmm15, xmm2
    vfmadd231sd xmm15, xmm9, xmm10
    vaddsd   xmm12, xmm12, xmm15
    vmulsd   xmm12, xmm12, xmm8
    vmovapd  xmm8, xmm13
    vfnmadd231sd xmm8, xmm12, xmm11
    vmovsd   xmm15, [rip + .Labs_mask]

    vblendvpd xmm7, xmm7, xmm8, xmm6
    vblendvpd xmm7, xmm7, xmm13, xmm5
    vorpd     xmm7, xmm7, xmm1
    vmulsd    xmm8, xmm0, [rip + .Lc0_hi_v]
    vblendvpd xmm7, xmm7, xmm8, xmm4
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
.Lsat_m1:    .quad 0x4017afb48dc96627, 0x4017afb48dc96627, 0x4017afb48dc96627, 0x4017afb48dc96627
.Lone_m1:    .quad 0x3fefffffffffffff, 0x3fefffffffffffff, 0x3fefffffffffffff, 0x3fefffffffffffff
.Lqnan_v:    .quad 0x0008000000000000, 0x0008000000000000, 0x0008000000000000, 0x0008000000000000
.Lc0_hi_v:   .quad 0x3ff20dd750429b6d, 0x3ff20dd750429b6d, 0x3ff20dd750429b6d, 0x3ff20dd750429b6d
.Lc0_lo_v:   .quad 0x3c71ae3a914fed80, 0x3c71ae3a914fed80, 0x3c71ae3a914fed80, 0x3c71ae3a914fed80
.Ls0_v:      .quad 0xbfd812746b0379e7, 0xbfd812746b0379e7, 0xbfd812746b0379e7, 0xbfd812746b0379e7
.Ls1_v:      .quad 0x3fbce2f21a042bd7, 0x3fbce2f21a042bd7, 0x3fbce2f21a042bd7, 0x3fbce2f21a042bd7
.Ls2_v:      .quad 0xbf9b82ce312882f8, 0xbf9b82ce312882f8, 0xbf9b82ce312882f8, 0xbf9b82ce312882f8
.Ls3_v:      .quad 0x3f7565bcd0e434bb, 0x3f7565bcd0e434bb, 0x3f7565bcd0e434bb, 0x3f7565bcd0e434bb
.Ls4_v:      .quad 0xbf4c02db3f4735cb, 0xbf4c02db3f4735cb, 0xbf4c02db3f4735cb, 0xbf4c02db3f4735cb
.Ls5_v:      .quad 0x3f1f9a324ddf0f34, 0x3f1f9a324ddf0f34, 0x3f1f9a324ddf0f34, 0x3f1f9a324ddf0f34
.Ls6_v:      .quad 0xbeef4d21efdafc7d, 0xbeef4d21efdafc7d, 0xbeef4d21efdafc7d, 0xbeef4d21efdafc7d
.Ls7_v:      .quad 0x3ebb9e2333703249, 0x3ebb9e2333703249, 0x3ebb9e2333703249, 0x3ebb9e2333703249
.Ls8_v:      .quad 0xbe85f39372686202, 0xbe85f39372686202, 0xbe85f39372686202, 0xbe85f39372686202
.Ls9_v:      .quad 0x3e4f8d476ab1a455, 0x3e4f8d476ab1a455, 0x3e4f8d476ab1a455, 0x3e4f8d476ab1a455
.Ls10_v:     .quad 0xbe13c1e91b012003, 0xbe13c1e91b012003, 0xbe13c1e91b012003, 0xbe13c1e91b012003
.Lp0_v:      .quad 0x3ff0000029aa5eeb, 0x3ff0000029aa5eeb, 0x3ff0000029aa5eeb, 0x3ff0000029aa5eeb
.Lp1_v:      .quad 0x3ffaf27aebd71938, 0x3ffaf27aebd71938, 0x3ffaf27aebd71938, 0x3ffaf27aebd71938
.Lp2_v:      .quad 0x3ff63affc1616145, 0x3ff63affc1616145, 0x3ff63affc1616145, 0x3ff63affc1616145
.Lp3_v:      .quad 0x3fe62c70fa36cfea, 0x3fe62c70fa36cfea, 0x3fe62c70fa36cfea, 0x3fe62c70fa36cfea
.Lp4_v:      .quad 0x3fcc06f755b1635f, 0x3fcc06f755b1635f, 0x3fcc06f755b1635f, 0x3fcc06f755b1635f
.Lp5_v:      .quad 0x3fa5753799e6d72a, 0x3fa5753799e6d72a, 0x3fa5753799e6d72a, 0x3fa5753799e6d72a
.Lq1_v:      .quad 0x40068029e9e389db, 0x40068029e9e389db, 0x40068029e9e389db, 0x40068029e9e389db
.Lq2_v:      .quad 0x400c812237394859, 0x400c812237394859, 0x400c812237394859, 0x400c812237394859
.Lq3_v:      .quad 0x40053989baa02827, 0x40053989baa02827, 0x40053989baa02827, 0x40053989baa02827
.Lq4_v:      .quad 0x3ff43eca6a0bc928, 0x3ff43eca6a0bc928, 0x3ff43eca6a0bc928, 0x3ff43eca6a0bc928
.Lq5_v:      .quad 0x3fd90fe60199c804, 0x3fd90fe60199c804, 0x3fd90fe60199c804, 0x3fd90fe60199c804
.Lq6_v:      .quad 0x3fb3043d1e8c9326, 0x3fb3043d1e8c9326, 0x3fb3043d1e8c9326, 0x3fb3043d1e8c9326
.Linv_ln2_v: .quad 0x3ff71547652b82fe, 0x3ff71547652b82fe, 0x3ff71547652b82fe, 0x3ff71547652b82fe
.Lln2_hi_v:  .quad 0x3fe62e42fefa3000, 0x3fe62e42fefa3000, 0x3fe62e42fefa3000, 0x3fe62e42fefa3000
.Lln2_lo_v:  .quad 0x3d53de6af278ece6, 0x3d53de6af278ece6, 0x3d53de6af278ece6, 0x3d53de6af278ece6
.Le2_v:      .quad 0x3fe0000000000000, 0x3fe0000000000000, 0x3fe0000000000000, 0x3fe0000000000000
.Le3_v:      .quad 0x3fc555555555555d, 0x3fc555555555555d, 0x3fc555555555555d, 0x3fc555555555555d
.Le4_v:      .quad 0x3fa555555555555a, 0x3fa555555555555a, 0x3fa555555555555a, 0x3fa555555555555a
.Le5_v:      .quad 0x3f81111111110326, 0x3f81111111110326, 0x3f81111111110326, 0x3f81111111110326
.Le6_v:      .quad 0x3f56c16c16c09b31, 0x3f56c16c16c09b31, 0x3f56c16c16c09b31, 0x3f56c16c16c09b31
.Le7_v:      .quad 0x3f2a01a01ac341d6, 0x3f2a01a01ac341d6, 0x3f2a01a01ac341d6, 0x3f2a01a01ac341d6
.Le8_v:      .quad 0x3efa01a022d9af27, 0x3efa01a022d9af27, 0x3efa01a022d9af27, 0x3efa01a022d9af27
.Le9_v:      .quad 0x3ec71ddfd4e9603d, 0x3ec71ddfd4e9603d, 0x3ec71ddfd4e9603d, 0x3ec71ddfd4e9603d
.Le10_v:     .quad 0x3e927e30d8f13aa1, 0x3e927e30d8f13aa1, 0x3e927e30d8f13aa1, 0x3e927e30d8f13aa1
.p2align 3
.Labs_mask:   .quad 0x7fffffffffffffff
.Lsign_bit:   .quad 0x8000000000000000
.Ltiny_b:     .quad 0x3e30000000000000
.Lone:        .quad 0x3ff0000000000000
.Lmagic_bias: .quad 0x43380000000003ff
.Ls11:        .quad 0x3dd0f8a27a51ad26
.Lp6:         .quad 0x3f702732937fdd5d
.Lq7:         .quad 0x3f7ca17241b0629f
.Le11:        .quad 0x3e5af5ec83abb276
.Le12:        .quad 0x3e2235e8a2aac2ab

.section .note.GNU-stack,"",@progbits
