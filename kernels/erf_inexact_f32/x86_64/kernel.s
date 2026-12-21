.intel_syntax noprefix
# void erf_inexact_f32(const float *x, float *out, size_t n);
#
# rdi = x, rsi = out, rdx = n. out[i] = erf(x[i]) within 2 ULP of scipy.special.erf.
#
# Clean-room IEEE-754 single-precision error function with pre-FP integer masking
# (zero flags on sNaN):
#   - small [2^-12, 1.0f): deg-5 minimax polynomial in a^2
#   - tail  [1.0f, 3.92f): 1 - exp(-a^2) * P3(a) / Q4(a) with TwoProd + deg-6 exp
# Out may alias x exactly.

.text
.globl erf_inexact_f32
.type erf_inexact_f32, @function
.p2align 4
erf_inexact_f32:
    vbroadcastss ymm15, [rip + .Labs_mask]
    vbroadcastss ymm14, [rip + .Lsign_bit]
    vbroadcastss ymm13, [rip + .Lone]

    cmp     rdx, 8
    jb      .Ltail

.p2align 4
.Lvec8:
    vmovups  ymm0, [rdi]
    vandps   ymm1, ymm0, ymm14              # sign
    vandps   ymm2, ymm0, ymm15              # |x|

    vpcmpgtd ymm3, ymm2, [rip + .Linf_v]    # is_nan
    vbroadcastss ymm4, [rip + .Ltiny_b]
    vpcmpgtd ymm4, ymm4, ymm2               # tiny (|x| < 2^-12)
    vpcmpgtd ymm5, ymm2, [rip + .Lsat_m1]   # sat (|x| >= SAT_B, incl inf/NaN)
    vpcmpgtd ymm6, ymm2, [rip + .Lone_m1]   # is_tail (|x| >= 1.0f)

    vpor     ymm7, ymm4, ymm5
    vandnps  ymm2, ymm7, ymm2               # safe a

    vpor     ymm8, ymm3, ymm7
    vptest   ymm8, ymm8
    jnz      .Lvec8_both
    vmovmskps eax, ymm6
    test     eax, eax
    jz       .Lvec8_small_only
    cmp      eax, 255
    je       .Lvec8_tail_only

.Lvec8_both:
    # --- Small path -> ymm7
    vmulps       ymm8, ymm2, ymm2
    vbroadcastss ymm9, [rip + .Ls5]
    vfmadd213ps  ymm9, ymm8, [rip + .Ls4_v]
    vfmadd213ps  ymm9, ymm8, [rip + .Ls3_v]
    vfmadd213ps  ymm9, ymm8, [rip + .Ls2_v]
    vfmadd213ps  ymm9, ymm8, [rip + .Ls1_v]
    vfmadd213ps  ymm9, ymm8, [rip + .Ls0_v]
    vmulps       ymm8, ymm2, ymm8
    vmulps       ymm7, ymm2, [rip + .Lc0_lo_v]
    vfmadd231ps  ymm7, ymm8, ymm9
    vfmadd231ps  ymm7, ymm2, [rip + .Lc0_hi_v]

    # --- Tail path -> ymm8
    vbroadcastss ymm9,  [rip + .Lp3]
    vbroadcastss ymm10, [rip + .Lq4]
    vfmadd213ps  ymm9,  ymm2, [rip + .Lp2_v]
    vfmadd213ps  ymm10, ymm2, [rip + .Lq3_v]
    vfmadd213ps  ymm9,  ymm2, [rip + .Lp1_v]
    vfmadd213ps  ymm10, ymm2, [rip + .Lq2_v]
    vfmadd213ps  ymm9,  ymm2, [rip + .Lp0_v]
    vfmadd213ps  ymm10, ymm2, [rip + .Lq1_v]
    vfmadd213ps  ymm10, ymm2, ymm13
    vdivps       ymm11, ymm9, ymm10         # erfcx(a)

    vmulps       ymm9, ymm2, ymm2
    vxorps       ymm10, ymm9, ymm14
    vfmadd231ps  ymm10, ymm2, ymm2          # s_lo
    vxorps       ymm2, ymm9, ymm14          # z

    vbroadcastss ymm12, [rip + .Lmagic_bias]
    vmovaps      ymm9, ymm12
    vfmadd231ps  ymm9, ymm2, [rip + .Linv_ln2_v]
    vsubps       ymm12, ymm9, ymm12
    vpslld       ymm9, ymm9, 23
    vfnmadd231ps ymm2, ymm12, [rip + .Lln2_hi_v]
    vfnmadd231ps ymm2, ymm12, [rip + .Lln2_lo_v]
    vsubps       ymm2, ymm2, ymm10          # r
    vmulps       ymm10, ymm2, ymm2          # r2

    vbroadcastss ymm12, [rip + .Le6]
    vfmadd213ps  ymm12, ymm10, [rip + .Le4_v]
    vfmadd213ps  ymm12, ymm10, [rip + .Le2_v]
    vbroadcastss ymm15, [rip + .Le5]
    vfmadd213ps  ymm15, ymm10, [rip + .Le3_v]
    vfmadd231ps  ymm12, ymm15, ymm2
    vfmadd231ps  ymm2, ymm10, ymm12
    vaddps       ymm2, ymm2, ymm13
    vmulps       ymm2, ymm2, ymm9           # exp(-a^2)
    vmovaps      ymm8, ymm13
    vfnmadd231ps ymm8, ymm2, ymm11
    vbroadcastss ymm15, [rip + .Labs_mask]

    vblendvps    ymm7, ymm7, ymm8, ymm6
    vblendvps    ymm7, ymm7, ymm13, ymm5
    vorps        ymm7, ymm7, ymm1
    vmulps       ymm8, ymm0, [rip + .Lc0_hi_v]
    vblendvps    ymm7, ymm7, ymm8, ymm4
    vorps        ymm0, ymm0, [rip + .Lqnan_v]
    vblendvps    ymm7, ymm7, ymm0, ymm3

    vmovups  [rsi], ymm7
    add      rdi, 32
    add      rsi, 32
    sub      rdx, 8
    cmp      rdx, 8
    jae      .Lvec8
    jmp      .Ltail

.Lvec8_small_only:
    vmulps       ymm8, ymm2, ymm2
    vbroadcastss ymm9, [rip + .Ls5]
    vfmadd213ps  ymm9, ymm8, [rip + .Ls4_v]
    vfmadd213ps  ymm9, ymm8, [rip + .Ls3_v]
    vfmadd213ps  ymm9, ymm8, [rip + .Ls2_v]
    vfmadd213ps  ymm9, ymm8, [rip + .Ls1_v]
    vfmadd213ps  ymm9, ymm8, [rip + .Ls0_v]
    vmulps       ymm8, ymm2, ymm8
    vmulps       ymm7, ymm2, [rip + .Lc0_lo_v]
    vfmadd231ps  ymm7, ymm8, ymm9
    vfmadd231ps  ymm7, ymm2, [rip + .Lc0_hi_v]
    vorps        ymm7, ymm7, ymm1
    vmovups  [rsi], ymm7
    add      rdi, 32
    add      rsi, 32
    sub      rdx, 8
    cmp      rdx, 8
    jae      .Lvec8
    jmp      .Ltail

.Lvec8_tail_only:
    vbroadcastss ymm9,  [rip + .Lp3]
    vbroadcastss ymm10, [rip + .Lq4]
    vfmadd213ps  ymm9,  ymm2, [rip + .Lp2_v]
    vfmadd213ps  ymm10, ymm2, [rip + .Lq3_v]
    vfmadd213ps  ymm9,  ymm2, [rip + .Lp1_v]
    vfmadd213ps  ymm10, ymm2, [rip + .Lq2_v]
    vfmadd213ps  ymm9,  ymm2, [rip + .Lp0_v]
    vfmadd213ps  ymm10, ymm2, [rip + .Lq1_v]
    vfmadd213ps  ymm10, ymm2, ymm13
    vdivps       ymm11, ymm9, ymm10
    vmulps       ymm9, ymm2, ymm2
    vxorps       ymm10, ymm9, ymm14
    vfmadd231ps  ymm10, ymm2, ymm2
    vxorps       ymm2, ymm9, ymm14
    vbroadcastss ymm12, [rip + .Lmagic_bias]
    vmovaps      ymm9, ymm12
    vfmadd231ps  ymm9, ymm2, [rip + .Linv_ln2_v]
    vsubps       ymm12, ymm9, ymm12
    vpslld       ymm9, ymm9, 23
    vfnmadd231ps ymm2, ymm12, [rip + .Lln2_hi_v]
    vfnmadd231ps ymm2, ymm12, [rip + .Lln2_lo_v]
    vsubps       ymm2, ymm2, ymm10
    vmulps       ymm10, ymm2, ymm2
    vbroadcastss ymm12, [rip + .Le6]
    vfmadd213ps  ymm12, ymm10, [rip + .Le4_v]
    vfmadd213ps  ymm12, ymm10, [rip + .Le2_v]
    vbroadcastss ymm15, [rip + .Le5]
    vfmadd213ps  ymm15, ymm10, [rip + .Le3_v]
    vfmadd231ps  ymm12, ymm15, ymm2
    vfmadd231ps  ymm2, ymm10, ymm12
    vaddps       ymm2, ymm2, ymm13
    vmulps       ymm2, ymm2, ymm9
    vmovaps      ymm8, ymm13
    vfnmadd231ps ymm8, ymm2, ymm11
    vorps        ymm8, ymm8, ymm1
    vbroadcastss ymm15, [rip + .Labs_mask]
    vmovups  [rsi], ymm8
    add      rdi, 32
    add      rsi, 32
    sub      rdx, 8
    cmp      rdx, 8
    jae      .Lvec8

.Ltail:
    test    rdx, rdx
    jz      .Ldone
.Ltail_loop:
    vmovss   xmm0, [rdi]
    vandps   xmm1, xmm0, xmm14
    vandps   xmm2, xmm0, xmm15

    vpcmpgtd xmm3, xmm2, [rip + .Linf_v]
    vmovss   xmm4, [rip + .Ltiny_b]
    vpcmpgtd xmm4, xmm4, xmm2
    vpcmpgtd xmm5, xmm2, [rip + .Lsat_m1]
    vpcmpgtd xmm6, xmm2, [rip + .Lone_m1]

    vpor     xmm7, xmm4, xmm5
    vandnps  xmm2, xmm7, xmm2

    vmulss   xmm8, xmm2, xmm2
    vmovss   xmm9, [rip + .Ls5]
    vfmadd213ss xmm9, xmm8, [rip + .Ls4_v]
    vfmadd213ss xmm9, xmm8, [rip + .Ls3_v]
    vfmadd213ss xmm9, xmm8, [rip + .Ls2_v]
    vfmadd213ss xmm9, xmm8, [rip + .Ls1_v]
    vfmadd213ss xmm9, xmm8, [rip + .Ls0_v]
    vmulss   xmm8, xmm2, xmm8
    vmulss   xmm7, xmm2, [rip + .Lc0_lo_v]
    vfmadd231ss xmm7, xmm8, xmm9
    vfmadd231ss xmm7, xmm2, [rip + .Lc0_hi_v]

    vmovss   xmm9,  [rip + .Lp3]
    vmovss   xmm10, [rip + .Lq4]
    vfmadd213ss xmm9,  xmm2, [rip + .Lp2_v]
    vfmadd213ss xmm10, xmm2, [rip + .Lq3_v]
    vfmadd213ss xmm9,  xmm2, [rip + .Lp1_v]
    vfmadd213ss xmm10, xmm2, [rip + .Lq2_v]
    vfmadd213ss xmm9,  xmm2, [rip + .Lp0_v]
    vfmadd213ss xmm10, xmm2, [rip + .Lq1_v]
    vfmadd213ss xmm10, xmm2, xmm13
    vdivss   xmm11, xmm9, xmm10
    vmulss   xmm9, xmm2, xmm2
    vxorps   xmm10, xmm9, xmm14
    vfmadd231ss xmm10, xmm2, xmm2
    vxorps   xmm2, xmm9, xmm14
    vmovss   xmm12, [rip + .Lmagic_bias]
    vmovaps  xmm9, xmm12
    vfmadd231ss xmm9, xmm2, [rip + .Linv_ln2_v]
    vsubss   xmm12, xmm9, xmm12
    vpslld   xmm9, xmm9, 23
    vfnmadd231ss xmm2, xmm12, [rip + .Lln2_hi_v]
    vfnmadd231ss xmm2, xmm12, [rip + .Lln2_lo_v]
    vsubss   xmm2, xmm2, xmm10
    vmulss   xmm10, xmm2, xmm2
    vmovss   xmm12, [rip + .Le6]
    vfmadd213ss xmm12, xmm10, [rip + .Le4_v]
    vfmadd213ss xmm12, xmm10, [rip + .Le2_v]
    vmovss   xmm15, [rip + .Le5]
    vfmadd213ss xmm15, xmm10, [rip + .Le3_v]
    vfmadd231ss xmm12, xmm15, xmm2
    vfmadd231ss xmm2, xmm10, xmm12
    vaddss   xmm2, xmm2, xmm13
    vmulss   xmm2, xmm2, xmm9
    vmovaps  xmm8, xmm13
    vfnmadd231ss xmm8, xmm2, xmm11
    vmovss   xmm15, [rip + .Labs_mask]

    vblendvps xmm7, xmm7, xmm8, xmm6
    vblendvps xmm7, xmm7, xmm13, xmm5
    vorps     xmm7, xmm7, xmm1
    vmulss    xmm8, xmm0, [rip + .Lc0_hi_v]
    vblendvps xmm7, xmm7, xmm8, xmm4
    vorps     xmm0, xmm0, [rip + .Lqnan_v]
    vblendvps xmm7, xmm7, xmm0, xmm3

    vmovss  [rsi], xmm7
    add     rdi, 4
    add     rsi, 4
    dec     rdx
    jnz     .Ltail_loop

.Ldone:
    vzeroupper
    ret

.section .rodata
.p2align 5
.Linf_v:     .long 0x7f800000,0x7f800000,0x7f800000,0x7f800000,0x7f800000,0x7f800000,0x7f800000,0x7f800000
.Lsat_m1:    .long 0x407ad444,0x407ad444,0x407ad444,0x407ad444,0x407ad444,0x407ad444,0x407ad444,0x407ad444
.Lone_m1:    .long 0x3f7fffff,0x3f7fffff,0x3f7fffff,0x3f7fffff,0x3f7fffff,0x3f7fffff,0x3f7fffff,0x3f7fffff
.Lqnan_v:    .long 0x00400000,0x00400000,0x00400000,0x00400000,0x00400000,0x00400000,0x00400000,0x00400000
.Lc0_hi_v:   .long 0x3f906ebb,0x3f906ebb,0x3f906ebb,0x3f906ebb,0x3f906ebb,0x3f906ebb,0x3f906ebb,0x3f906ebb
.Lc0_lo_v:   .long 0xb37bd649,0xb37bd649,0xb37bd649,0xb37bd649,0xb37bd649,0xb37bd649,0xb37bd649,0xb37bd649
.Ls0_v:      .long 0xbec093a3,0xbec093a3,0xbec093a3,0xbec093a3,0xbec093a3,0xbec093a3,0xbec093a3,0xbec093a3
.Ls1_v:      .long 0x3de7175e,0x3de7175e,0x3de7175e,0x3de7175e,0x3de7175e,0x3de7175e,0x3de7175e,0x3de7175e
.Ls2_v:      .long 0xbcdc0d11,0xbcdc0d11,0xbcdc0d11,0xbcdc0d11,0xbcdc0d11,0xbcdc0d11,0xbcdc0d11,0xbcdc0d11
.Ls3_v:      .long 0x3baa8b2c,0x3baa8b2c,0x3baa8b2c,0x3baa8b2c,0x3baa8b2c,0x3baa8b2c,0x3baa8b2c,0x3baa8b2c
.Ls4_v:      .long 0xba55f62a,0xba55f62a,0xba55f62a,0xba55f62a,0xba55f62a,0xba55f62a,0xba55f62a,0xba55f62a
.Lp0_v:      .long 0x3f7fefb7,0x3f7fefb7,0x3f7fefb7,0x3f7fefb7,0x3f7fefb7,0x3f7fefb7,0x3f7fefb7,0x3f7fefb7
.Lp1_v:      .long 0x3f886350,0x3f886350,0x3f886350,0x3f886350,0x3f886350,0x3f886350,0x3f886350,0x3f886350
.Lp2_v:      .long 0x3f048656,0x3f048656,0x3f048656,0x3f048656,0x3f048656,0x3f048656,0x3f048656,0x3f048656
.Lq1_v:      .long 0x400c4d3c,0x400c4d3c,0x400c4d3c,0x400c4d3c,0x400c4d3c,0x400c4d3c,0x400c4d3c,0x400c4d3c
.Lq2_v:      .long 0x3fff97b5,0x3fff97b5,0x3fff97b5,0x3fff97b5,0x3fff97b5,0x3fff97b5,0x3fff97b5,0x3fff97b5
.Lq3_v:      .long 0x3f6abe4a,0x3f6abe4a,0x3f6abe4a,0x3f6abe4a,0x3f6abe4a,0x3f6abe4a,0x3f6abe4a,0x3f6abe4a
.Linv_ln2_v: .long 0x3fb8aa3b,0x3fb8aa3b,0x3fb8aa3b,0x3fb8aa3b,0x3fb8aa3b,0x3fb8aa3b,0x3fb8aa3b,0x3fb8aa3b
.Lln2_hi_v:  .long 0x3f317200,0x3f317200,0x3f317200,0x3f317200,0x3f317200,0x3f317200,0x3f317200,0x3f317200
.Lln2_lo_v:  .long 0x35bfbe8e,0x35bfbe8e,0x35bfbe8e,0x35bfbe8e,0x35bfbe8e,0x35bfbe8e,0x35bfbe8e,0x35bfbe8e
.Le2_v:      .long 0x3f000000,0x3f000000,0x3f000000,0x3f000000,0x3f000000,0x3f000000,0x3f000000,0x3f000000
.Le3_v:      .long 0x3e2aaa47,0x3e2aaa47,0x3e2aaa47,0x3e2aaa47,0x3e2aaa47,0x3e2aaa47,0x3e2aaa47,0x3e2aaa47
.Le4_v:      .long 0x3d2aaa2f,0x3d2aaa2f,0x3d2aaa2f,0x3d2aaa2f,0x3d2aaa2f,0x3d2aaa2f,0x3d2aaa2f,0x3d2aaa2f
.p2align 2
.Labs_mask:   .long 0x7fffffff
.Lsign_bit:   .long 0x80000000
.Ltiny_b:     .long 0x39800000
.Lone:        .long 0x3f800000
.Lmagic_bias: .long 0x4b40007f
.Ls5:         .long 0x38afbc78
.Lp3:         .long 0x3debcd1e
.Lq4:         .long 0x3e50ffd7
.Le5:         .long 0x3c091da6
.Le6:         .long 0x3ab6d9f2

.section .note.GNU-stack,"",@progbits
