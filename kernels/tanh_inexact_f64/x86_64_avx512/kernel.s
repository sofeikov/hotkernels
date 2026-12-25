.intel_syntax noprefix
# void tanh_inexact_f64(const double *x, double *out, size_t n);
#
# rdi = x, rsi = out, rdx = n. out[i] = tanh(x[i]) within 1 ULP.
#
# Clean-room AVX-512 (x86-64-v4) table-free IEEE-754 double-precision
# hyperbolic tangent with pre-FP integer masking (zero flags on sNaN and
# subnormals):
#   - small [2^-28, 0.75):  a + a^3 * P5(a^2) / Q5(a^2)  (Pade [5/5])
#   - med   [0.75, 19.062): 1 - 2 / (exp(2*a) + 1)       (deg-13 exp)
# v3:
#   - Always enters .Lvec8 first (zero wasted checks on mixed vectors).
#   - When all 8 lanes are pure small (or pure med) and rdx >= 16, peeks at
#     the next 8 lanes and runs a 2x-unrolled 16-lane fast path to overlap
#     two independent 512-bit divisions (.Lvec16_small_only / .Lvec16_med_only).
#   - On .Lvec8_both, overlaps Pade vdivpd with exp(2*a) reduction/Horner.
# Out may alias x exactly.

.text
.globl tanh_inexact_f64
.type tanh_inexact_f64, @function
.p2align 6
tanh_inexact_f64:
    vbroadcastsd zmm16, [rip + .Labs_mask]
    vbroadcastsd zmm17, [rip + .Lsign_bit]
    vbroadcastsd zmm18, [rip + .Lone]
    vbroadcastsd zmm19, [rip + .Ltwo]
    vbroadcastsd zmm20, [rip + .Linf]
    vbroadcastsd zmm21, [rip + .Ltiny_b]
    vbroadcastsd zmm22, [rip + .Lsat_m1]
    vbroadcastsd zmm23, [rip + .Lsw_m1]
    vbroadcastsd zmm24, [rip + .Lqnan]
    vbroadcastsd zmm25, [rip + .Lmagic_bias]
    vbroadcastsd zmm26, [rip + .Linv_ln2]
    vbroadcastsd zmm27, [rip + .Lln2_hi]
    vbroadcastsd zmm28, [rip + .Lln2_lo]

    cmp     rdx, 8
    jb      .Ltail

.p2align 6
.Lvec8:
    vmovupd  zmm0, [rdi]                    # orig x
    vpandq   zmm1, zmm0, zmm17              # sign
    vpandq   zmm2, zmm0, zmm16              # |x|

    # Classify in integer/opmask registers BEFORE any FP instruction.
    vpcmpuq  k1, zmm2, zmm20, 6             # is_nan (|x| > inf)
    vpcmpuq  k2, zmm21, zmm2, 6             # tiny (|x| < 2^-28)
    vpcmpuq  k3, zmm2, zmm22, 6             # sat (|x| >= SAT_B, incl inf/NaN)
    vpcmpuq  k4, zmm2, zmm23, 6             # is_med (|x| >= 0.75)

    korw     k5, k2, k3                     # tiny | sat
    knotw    k6, k5
    vmovdqa64 zmm2{k6}{z}, zmm2             # safe a in [0, SAT_B)

    korw     k7, k1, k5                     # nan | tiny | sat
    kortestw k7, k7
    jnz      .Lvec8_both
    kmovb    eax, k4
    test     eax, eax
    jz       .Lvec8_small_check16
    cmp      eax, 0xff
    je       .Lvec8_med_check16

.Lvec8_both:
    # --- Interleaved Pade [5/5] and exp(2*a) so both vdivpd overlap in flight.
    vmulpd       zmm7, zmm2, zmm2           # t = a^2
    vbroadcastsd zmm8, [rip + .Lp5]
    vbroadcastsd zmm9, [rip + .Lq5]
    vfmadd213pd  zmm8, zmm7, [rip + .Lp4]{1to8}
    vfmadd213pd  zmm9, zmm7, [rip + .Lq4]{1to8}
    vfmadd213pd  zmm8, zmm7, [rip + .Lp3]{1to8}
    vfmadd213pd  zmm9, zmm7, [rip + .Lq3]{1to8}
    vfmadd213pd  zmm8, zmm7, [rip + .Lp2]{1to8}
    vfmadd213pd  zmm9, zmm7, [rip + .Lq2]{1to8}
    vfmadd213pd  zmm8, zmm7, [rip + .Lp1]{1to8}
    vfmadd213pd  zmm9, zmm7, [rip + .Lq1]{1to8}
    vfmadd213pd  zmm8, zmm7, [rip + .Lp0]{1to8}
    vfmadd213pd  zmm9, zmm7, zmm18          # Q(t)
    vdivpd       zmm6, zmm8, zmm9
    vmulpd       zmm7, zmm2, zmm7           # a^3

    # --- Medium path: deg-13 exp(2*a) + 1 - 2/(ex + 1)
    vaddpd       zmm3, zmm2, zmm2           # z = 2*a
    vmovapd      zmm8, zmm25
    vfmadd231pd  zmm8, zmm3, zmm26          # k_magic
    vsubpd       zmm9, zmm8, zmm25          # k
    vpsllq       zmm8, zmm8, 52             # scale = 2^k
    vfnmadd231pd zmm3, zmm9, zmm27
    vfnmadd231pd zmm3, zmm9, zmm28          # r
    vmulpd       zmm9, zmm3, zmm3           # r2

    vbroadcastsd zmm10, [rip + .Le12]
    vbroadcastsd zmm11, [rip + .Le13]
    vfmadd213pd  zmm10, zmm9, [rip + .Le10]{1to8}
    vfmadd213pd  zmm11, zmm9, [rip + .Le11]{1to8}
    vfmadd213pd  zmm10, zmm9, [rip + .Le8]{1to8}
    vfmadd213pd  zmm11, zmm9, [rip + .Le9]{1to8}
    vfmadd213pd  zmm10, zmm9, [rip + .Le6]{1to8}
    vfmadd213pd  zmm11, zmm9, [rip + .Le7]{1to8}
    vfmadd213pd  zmm10, zmm9, [rip + .Le4]{1to8}
    vfmadd213pd  zmm11, zmm9, [rip + .Le5]{1to8}
    vfmadd213pd  zmm10, zmm9, [rip + .Le2]{1to8}
    vfmadd213pd  zmm11, zmm9, [rip + .Le3]{1to8}

    vfmadd231pd  zmm10, zmm11, zmm3         # p
    vaddpd       zmm11, zmm18, zmm3         # sh
    vsubpd       zmm12, zmm18, zmm11
    vaddpd       zmm12, zmm12, zmm3         # sl
    vfmadd231pd  zmm12, zmm9, zmm10
    vaddpd       zmm11, zmm11, zmm12        # exp(r)
    vfmadd213pd  zmm11, zmm8, zmm18         # exp(2*a) + 1
    vdivpd       zmm11, zmm19, zmm11        # 2 / (exp(2*a) + 1)

    vfmadd213pd  zmm7, zmm6, zmm2           # res_small in zmm7
    vsubpd       zmm11, zmm18, zmm11        # res_med in zmm11

    vblendmpd    zmm7{k4}, zmm7, zmm11
    vblendmpd    zmm7{k3}, zmm7, zmm18
    vporq        zmm7, zmm7, zmm1
    vblendmpd    zmm7{k2}, zmm7, zmm0
    vporq        zmm0, zmm0, zmm24
    vblendmpd    zmm7{k1}, zmm7, zmm0

    vmovupd  [rsi], zmm7
    add      rdi, 64
    add      rsi, 64
    sub      rdx, 8
    cmp      rdx, 8
    jae      .Lvec8
    jmp      .Ltail

.p2align 4
.Lvec8_small_check16:
    cmp      rdx, 16
    jb       .Lvec8_small_only
    vmovupd  zmm14, [rdi + 64]
    vpandq   zmm3, zmm14, zmm16             # |xB|
    vpcmpuq  k5, zmm21, zmm3, 6             # tinyB
    vpcmpuq  k6, zmm3, zmm23, 6             # |xB| >= 0.75 (incl sat/inf/NaN)
    kortestw k5, k6
    jnz      .Lvec8_small_only

    # 2x-unrolled pure-small fast path (16 lanes, two vdivpd in flight).
    vpandq       zmm15, zmm14, zmm17        # signB
    vmulpd       zmm4, zmm2, zmm2           # tA = aA^2
    vmulpd       zmm5, zmm3, zmm3           # tB = aB^2
    vbroadcastsd zmm6, [rip + .Lp5]
    vbroadcastsd zmm8, [rip + .Lq5]
    vmovapd      zmm7, zmm6
    vmovapd      zmm9, zmm8
    vfmadd213pd  zmm6, zmm4, [rip + .Lp4]{1to8}
    vfmadd213pd  zmm7, zmm5, [rip + .Lp4]{1to8}
    vfmadd213pd  zmm8, zmm4, [rip + .Lq4]{1to8}
    vfmadd213pd  zmm9, zmm5, [rip + .Lq4]{1to8}
    vfmadd213pd  zmm6, zmm4, [rip + .Lp3]{1to8}
    vfmadd213pd  zmm7, zmm5, [rip + .Lp3]{1to8}
    vfmadd213pd  zmm8, zmm4, [rip + .Lq3]{1to8}
    vfmadd213pd  zmm9, zmm5, [rip + .Lq3]{1to8}
    vfmadd213pd  zmm6, zmm4, [rip + .Lp2]{1to8}
    vfmadd213pd  zmm7, zmm5, [rip + .Lp2]{1to8}
    vfmadd213pd  zmm8, zmm4, [rip + .Lq2]{1to8}
    vfmadd213pd  zmm9, zmm5, [rip + .Lq2]{1to8}
    vfmadd213pd  zmm6, zmm4, [rip + .Lp1]{1to8}
    vfmadd213pd  zmm7, zmm5, [rip + .Lp1]{1to8}
    vfmadd213pd  zmm8, zmm4, [rip + .Lq1]{1to8}
    vfmadd213pd  zmm9, zmm5, [rip + .Lq1]{1to8}
    vfmadd213pd  zmm6, zmm4, [rip + .Lp0]{1to8}
    vfmadd213pd  zmm7, zmm5, [rip + .Lp0]{1to8}
    vfmadd213pd  zmm8, zmm4, zmm18
    vfmadd213pd  zmm9, zmm5, zmm18
    vmulpd       zmm4, zmm2, zmm4           # aA^3
    vmulpd       zmm5, zmm3, zmm5           # aB^3
    vdivpd       zmm6, zmm6, zmm8
    vdivpd       zmm7, zmm7, zmm9
    vfmadd213pd  zmm4, zmm6, zmm2
    vfmadd213pd  zmm5, zmm7, zmm3
    vporq        zmm4, zmm4, zmm1
    vporq        zmm5, zmm5, zmm15
    vmovupd      [rsi], zmm4
    vmovupd      [rsi + 64], zmm5
    add          rdi, 128
    add          rsi, 128
    sub          rdx, 16
    cmp          rdx, 8
    jae          .Lvec8
    jmp          .Ltail

.Lvec8_small_only:
    vmulpd       zmm7, zmm2, zmm2
    vbroadcastsd zmm8, [rip + .Lp5]
    vbroadcastsd zmm9, [rip + .Lq5]
    vfmadd213pd  zmm8, zmm7, [rip + .Lp4]{1to8}
    vfmadd213pd  zmm9, zmm7, [rip + .Lq4]{1to8}
    vfmadd213pd  zmm8, zmm7, [rip + .Lp3]{1to8}
    vfmadd213pd  zmm9, zmm7, [rip + .Lq3]{1to8}
    vfmadd213pd  zmm8, zmm7, [rip + .Lp2]{1to8}
    vfmadd213pd  zmm9, zmm7, [rip + .Lq2]{1to8}
    vfmadd213pd  zmm8, zmm7, [rip + .Lp1]{1to8}
    vfmadd213pd  zmm9, zmm7, [rip + .Lq1]{1to8}
    vfmadd213pd  zmm8, zmm7, [rip + .Lp0]{1to8}
    vfmadd213pd  zmm9, zmm7, zmm18
    vmulpd       zmm7, zmm2, zmm7
    vdivpd       zmm8, zmm8, zmm9
    vfmadd213pd  zmm7, zmm8, zmm2
    vporq        zmm7, zmm7, zmm1
    vmovupd  [rsi], zmm7
    add      rdi, 64
    add      rsi, 64
    sub      rdx, 8
    cmp      rdx, 8
    jae      .Lvec8
    jmp      .Ltail

.p2align 4
.Lvec8_med_check16:
    cmp      rdx, 16
    jb       .Lvec8_med_only
    vmovupd  zmm14, [rdi + 64]
    vpandq   zmm3, zmm14, zmm16             # |xB|
    vpcmpuq  k5, zmm23, zmm3, 5             # |xB| <= sw_m1 (i.e. < 0.75)
    vpcmpuq  k6, zmm3, zmm22, 6             # satB (incl inf/NaN)
    kortestw k5, k6
    jnz      .Lvec8_med_only

    # 2x-unrolled pure-med fast path (16 lanes, two vdivpd in flight).
    vpandq       zmm15, zmm14, zmm17        # signB
    vaddpd       zmm2, zmm2, zmm2
    vaddpd       zmm3, zmm3, zmm3
    vmovapd      zmm4, zmm25
    vmovapd      zmm5, zmm25
    vfmadd231pd  zmm4, zmm2, zmm26
    vfmadd231pd  zmm5, zmm3, zmm26
    vsubpd       zmm6, zmm4, zmm25
    vsubpd       zmm7, zmm5, zmm25
    vpsllq       zmm4, zmm4, 52
    vpsllq       zmm5, zmm5, 52
    vfnmadd231pd zmm2, zmm6, zmm27
    vfnmadd231pd zmm3, zmm7, zmm27
    vfnmadd231pd zmm2, zmm6, zmm28
    vfnmadd231pd zmm3, zmm7, zmm28
    vmulpd       zmm6, zmm2, zmm2
    vmulpd       zmm7, zmm3, zmm3
    vbroadcastsd zmm8,  [rip + .Le12]
    vbroadcastsd zmm10, [rip + .Le13]
    vmovapd      zmm9,  zmm8
    vmovapd      zmm11, zmm10
    vfmadd213pd  zmm8,  zmm6, [rip + .Le10]{1to8}
    vfmadd213pd  zmm9,  zmm7, [rip + .Le10]{1to8}
    vfmadd213pd  zmm10, zmm6, [rip + .Le11]{1to8}
    vfmadd213pd  zmm11, zmm7, [rip + .Le11]{1to8}
    vfmadd213pd  zmm8,  zmm6, [rip + .Le8]{1to8}
    vfmadd213pd  zmm9,  zmm7, [rip + .Le8]{1to8}
    vfmadd213pd  zmm10, zmm6, [rip + .Le9]{1to8}
    vfmadd213pd  zmm11, zmm7, [rip + .Le9]{1to8}
    vfmadd213pd  zmm8,  zmm6, [rip + .Le6]{1to8}
    vfmadd213pd  zmm9,  zmm7, [rip + .Le6]{1to8}
    vfmadd213pd  zmm10, zmm6, [rip + .Le7]{1to8}
    vfmadd213pd  zmm11, zmm7, [rip + .Le7]{1to8}
    vfmadd213pd  zmm8,  zmm6, [rip + .Le4]{1to8}
    vfmadd213pd  zmm9,  zmm7, [rip + .Le4]{1to8}
    vfmadd213pd  zmm10, zmm6, [rip + .Le5]{1to8}
    vfmadd213pd  zmm11, zmm7, [rip + .Le5]{1to8}
    vfmadd213pd  zmm8,  zmm6, [rip + .Le2]{1to8}
    vfmadd213pd  zmm9,  zmm7, [rip + .Le2]{1to8}
    vfmadd213pd  zmm10, zmm6, [rip + .Le3]{1to8}
    vfmadd213pd  zmm11, zmm7, [rip + .Le3]{1to8}
    vfmadd231pd  zmm8, zmm10, zmm2
    vfmadd231pd  zmm9, zmm11, zmm3
    vaddpd       zmm10, zmm18, zmm2
    vaddpd       zmm11, zmm18, zmm3
    vsubpd       zmm12, zmm18, zmm10
    vsubpd       zmm13, zmm18, zmm11
    vaddpd       zmm12, zmm12, zmm2
    vaddpd       zmm13, zmm13, zmm3
    vfmadd231pd  zmm12, zmm6, zmm8
    vfmadd231pd  zmm13, zmm7, zmm9
    vaddpd       zmm10, zmm10, zmm12
    vaddpd       zmm11, zmm11, zmm13
    vfmadd213pd  zmm10, zmm4, zmm18
    vfmadd213pd  zmm11, zmm5, zmm18
    vdivpd       zmm10, zmm19, zmm10
    vdivpd       zmm11, zmm19, zmm11
    vsubpd       zmm10, zmm18, zmm10
    vsubpd       zmm11, zmm18, zmm11
    vporq        zmm10, zmm10, zmm1
    vporq        zmm11, zmm11, zmm15
    vmovupd      [rsi], zmm10
    vmovupd      [rsi + 64], zmm11
    add          rdi, 128
    add          rsi, 128
    sub          rdx, 16
    cmp          rdx, 8
    jae          .Lvec8
    jmp          .Ltail

.Lvec8_med_only:
    vaddpd       zmm2, zmm2, zmm2
    vmovapd      zmm8, zmm25
    vfmadd231pd  zmm8, zmm2, zmm26
    vsubpd       zmm9, zmm8, zmm25
    vpsllq       zmm8, zmm8, 52
    vfnmadd231pd zmm2, zmm9, zmm27
    vfnmadd231pd zmm2, zmm9, zmm28
    vmulpd       zmm9, zmm2, zmm2
    vbroadcastsd zmm10, [rip + .Le12]
    vbroadcastsd zmm11, [rip + .Le13]
    vfmadd213pd  zmm10, zmm9, [rip + .Le10]{1to8}
    vfmadd213pd  zmm11, zmm9, [rip + .Le11]{1to8}
    vfmadd213pd  zmm10, zmm9, [rip + .Le8]{1to8}
    vfmadd213pd  zmm11, zmm9, [rip + .Le9]{1to8}
    vfmadd213pd  zmm10, zmm9, [rip + .Le6]{1to8}
    vfmadd213pd  zmm11, zmm9, [rip + .Le7]{1to8}
    vfmadd213pd  zmm10, zmm9, [rip + .Le4]{1to8}
    vfmadd213pd  zmm11, zmm9, [rip + .Le5]{1to8}
    vfmadd213pd  zmm10, zmm9, [rip + .Le2]{1to8}
    vfmadd213pd  zmm11, zmm9, [rip + .Le3]{1to8}
    vfmadd231pd  zmm10, zmm11, zmm2
    vaddpd       zmm11, zmm18, zmm2
    vsubpd       zmm12, zmm18, zmm11
    vaddpd       zmm12, zmm12, zmm2
    vfmadd231pd  zmm12, zmm9, zmm10
    vaddpd       zmm11, zmm11, zmm12
    vfmadd213pd  zmm11, zmm8, zmm18
    vdivpd       zmm11, zmm19, zmm11
    vsubpd       zmm11, zmm18, zmm11
    vporq        zmm11, zmm11, zmm1
    vmovupd  [rsi], zmm11
    add      rdi, 64
    add      rsi, 64
    sub      rdx, 8
    cmp      rdx, 8
    jae      .Lvec8

.Ltail:
    test    rdx, rdx
    jz      .Ldone
.Ltail_loop:
    vmovsd  xmm0, [rdi]
    vandpd  xmm1, xmm0, xmm17
    vandpd  xmm2, xmm0, xmm16

    vpcmpuq k1, xmm2, xmm20, 6
    vpcmpuq k2, xmm21, xmm2, 6
    vpcmpuq k3, xmm2, xmm22, 6
    vpcmpuq k4, xmm2, xmm23, 6

    korw    k5, k2, k3
    knotw   k6, k5
    vmovdqa64 xmm2{k6}{z}, xmm2

    vmulsd   xmm7, xmm2, xmm2
    vmovsd   xmm8, [rip + .Lp5]
    vmovsd   xmm9, [rip + .Lq5]
    vfmadd213sd xmm8, xmm7, [rip + .Lp4]
    vfmadd213sd xmm9, xmm7, [rip + .Lq4]
    vfmadd213sd xmm8, xmm7, [rip + .Lp3]
    vfmadd213sd xmm9, xmm7, [rip + .Lq3]
    vfmadd213sd xmm8, xmm7, [rip + .Lp2]
    vfmadd213sd xmm9, xmm7, [rip + .Lq2]
    vfmadd213sd xmm8, xmm7, [rip + .Lp1]
    vfmadd213sd xmm9, xmm7, [rip + .Lq1]
    vfmadd213sd xmm8, xmm7, [rip + .Lp0]
    vfmadd213sd xmm9, xmm7, xmm18
    vdivsd   xmm6, xmm8, xmm9
    vmulsd   xmm7, xmm2, xmm7

    vaddsd   xmm3, xmm2, xmm2
    vmovapd  xmm8, xmm25
    vfmadd231sd xmm8, xmm3, xmm26
    vsubsd   xmm9, xmm8, xmm25
    vpsllq   xmm8, xmm8, 52
    vfnmadd231sd xmm3, xmm9, xmm27
    vfnmadd231sd xmm3, xmm9, xmm28
    vmulsd   xmm9, xmm3, xmm3
    vmovsd   xmm10, [rip + .Le12]
    vmovsd   xmm11, [rip + .Le13]
    vfmadd213sd xmm10, xmm9, [rip + .Le10]
    vfmadd213sd xmm11, xmm9, [rip + .Le11]
    vfmadd213sd xmm10, xmm9, [rip + .Le8]
    vfmadd213sd xmm11, xmm9, [rip + .Le9]
    vfmadd213sd xmm10, xmm9, [rip + .Le6]
    vfmadd213sd xmm11, xmm9, [rip + .Le7]
    vfmadd213sd xmm10, xmm9, [rip + .Le4]
    vfmadd213sd xmm11, xmm9, [rip + .Le5]
    vfmadd213sd xmm10, xmm9, [rip + .Le2]
    vfmadd213sd xmm11, xmm9, [rip + .Le3]
    vfmadd231sd xmm10, xmm11, xmm3
    vaddsd   xmm11, xmm18, xmm3
    vsubsd   xmm12, xmm18, xmm11
    vaddsd   xmm12, xmm12, xmm3
    vfmadd231sd xmm12, xmm9, xmm10
    vaddsd   xmm11, xmm11, xmm12
    vfmadd213sd xmm11, xmm8, xmm18
    vdivsd   xmm11, xmm19, xmm11

    vfmadd213sd xmm7, xmm6, xmm2
    vsubsd   xmm11, xmm18, xmm11

    vblendmpd xmm7{k4}, xmm7, xmm11
    vblendmpd xmm7{k3}, xmm7, xmm18
    vporq     xmm7, xmm7, xmm1
    vblendmpd xmm7{k2}, xmm7, xmm0
    vporq     xmm0, xmm0, xmm24
    vblendmpd xmm7{k1}, xmm7, xmm0

    vmovsd  [rsi], xmm7
    add     rdi, 8
    add     rsi, 8
    dec     rdx
    jnz     .Ltail_loop

.Ldone:
    vzeroupper
    ret

.size tanh_inexact_f64, .-tanh_inexact_f64

.section .rodata
.p2align 3
.Labs_mask:   .quad 0x7fffffffffffffff
.Lsign_bit:   .quad 0x8000000000000000
.Linf:        .quad 0x7ff0000000000000
.Ltiny_b:     .quad 0x3e30000000000000
.Lsat_m1:     .quad 0x40330fc1931f09c9
.Lsw_m1:      .quad 0x3fe7ffffffffffff
.Lqnan:       .quad 0x0008000000000000
.Lone:        .quad 0x3ff0000000000000
.Ltwo:        .quad 0x4000000000000000
.Lmagic_bias: .quad 0x43380000000003ff
.Linv_ln2:    .quad 0x3ff71547652b82fe
.Lln2_hi:     .quad 0x3fe62e42fefa3000
.Lln2_lo:     .quad 0x3d53de6af278ece6
.Lp0:         .quad 0xbfd5555555555555
.Lp1:         .quad 0xbf9a7cf9c57dfccf
.Lp2:         .quad 0xbf418b0bdf9ff546
.Lp3:         .quad 0xbecf15d1abafa523
.Lp4:         .quad 0xbe3ee5ed48b22a94
.Lp5:         .quad 0xbd2af8e50a449197
.Lq1:         .quad 0x3fde91086ea13900
.Lq2:         .quad 0x3f9f7ae26e67a8c1
.Lq3:         .quad 0x3f4358b54dfb2355
.Lq4:         .quad 0x3ed0670f107dc801
.Lq5:         .quad 0x3e3f84201c11e3c0
.Le2:         .quad 0x3fe0000000000000
.Le3:         .quad 0x3fc5555555555555
.Le4:         .quad 0x3fa5555555555555
.Le5:         .quad 0x3f81111111111111
.Le6:         .quad 0x3f56c16c16c16c17
.Le7:         .quad 0x3f2a01a01a01a01a
.Le8:         .quad 0x3efa01a01a01a01a
.Le9:         .quad 0x3ec71de3a556c734
.Le10:        .quad 0x3e927e4fb7789f5c
.Le11:        .quad 0x3e5ae64567f544e4
.Le12:        .quad 0x3e21eed8eff8d898
.Le13:        .quad 0x3de6124613a86d09

.section .note.GNU-stack,"",@progbits
