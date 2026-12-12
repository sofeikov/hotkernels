.intel_syntax noprefix
# void cos_inexact_f64(const double *x, double *out, size_t n);
#
# rdi = x, rsi = out, rdx = n. out[i] = cos(x[i]) within 1 ULP.
#
# Clean-room IEEE-754 double-precision cosine with no dependency on any C
# library.
#   - Fast path (|x| == 0 or 2^-200 <= |x| < 2^20): 3-term Cody-Waite
#     reduction mod pi/2 with Knuth TwoSum compensation into (rh, rl),
#     degree-17 sine and degree-18 cosine Taylor polynomials (2-way Horner in
#     r^2 with TwoProd on r^2 and r^3 and FastTwoSum on 1 - 0.5*r^2), then
#     branchless quadrant selection. Processes 4 elements (1 AVX2 vector) per
#     iteration with zero stack spills.
#   - Slow path: exact 192-bit Payne-Hanek range reduction for |x| >= 2^20
#     (up to DBL_MAX), exact 1.0 with no flags for 0 < |x| < 2^-200,
#     NaN + FE_INVALID for +/-inf, and quieted NaN for NaN.

.text
.globl cos_inexact_f64
.type cos_inexact_f64, @function
.p2align 4
cos_inexact_f64:
    vbroadcastsd ymm15, [rip + .Lsign_bit]
    vbroadcastsd ymm14, [rip + .Llo_bound]
    vbroadcastsd ymm13, [rip + .Lhi_bound_m1]
    vbroadcastsd ymm12, [rip + .Lmagic]

    cmp     rdx, 4
    jb      .Ltail

.p2align 4
.Lvec4:
    vmovupd ymm0, [rdi]                 # x

    # Fast path iff ax == 0 or 2^-200 <= ax < 2^20.
    # bad = (ax > HI_M1) | ((ax < LO) & (ax > 0)).
    vandnpd ymm1, ymm15, ymm0           # ax
    vpxor   ymm4, ymm4, ymm4
    vpcmpgtq ymm2, ymm1, ymm13          # ax >= 2^20 (includes inf, NaN)
    vpcmpgtq ymm3, ymm14, ymm1          # ax < 2^-200
    vpcmpgtq ymm4, ymm1, ymm4           # ax != 0
    vpand   ymm3, ymm3, ymm4
    vpor    ymm2, ymm2, ymm3
    vptest  ymm2, ymm2
    jnz     .Lvec4_slow

    # k_magic = fma(x, 2/pi, MAGIC); k = k_magic - MAGIC.
    vmovapd ymm1, ymm12
    vfmadd231pd ymm1, ymm0, [rip + .Linv_pi2_v] # k_magic
    vsubpd  ymm2, ymm1, ymm12           # k

    # Quadrant masks:
    #   ymm11 = pick_sin = k_magic << 63  (sign bit is q & 1)
    #   ymm10 = neg_mask = ((k_magic + 1) << 62) & SIGN_BIT
    vpsllq  ymm11, ymm1, 63
    vpaddq  ymm10, ymm1, [rip + .Lint1_v]
    vpsllq  ymm10, ymm10, 62
    vandpd  ymm10, ymm10, ymm15

    # 3-term Cody-Waite with Knuth TwoSum into (r=ymm0, rl=ymm1).
    vfnmadd231pd ymm0, ymm2, [rip + .Lpi2_1_v]  # r1
    vxorpd  ymm3, ymm2, ymm15                   # -k
    vmulpd  ymm4, ymm3, [rip + .Lpi2_2_v]       # w
    vaddpd  ymm5, ymm0, ymm4                    # r2
    vsubpd  ymm6, ymm5, ymm0                    # v
    vsubpd  ymm7, ymm5, ymm6                    # r2 - v
    vsubpd  ymm0, ymm0, ymm7
    vsubpd  ymm4, ymm4, ymm6
    vaddpd  ymm1, ymm0, ymm4                    # e2
    vfnmadd231pd ymm1, ymm2, [rip + .Lpi2_3_v]  # r_lo
    vaddpd  ymm0, ymm5, ymm1                    # r
    vsubpd  ymm5, ymm5, ymm0
    vaddpd  ymm1, ymm5, ymm1                    # rl

    # Powers: rr=ymm2, r4=ymm3, r3=ymm4.
    vmulpd  ymm2, ymm0, ymm0                    # rr
    vmulpd  ymm3, ymm2, ymm2                    # r4
    vmulpd  ymm4, ymm0, ymm2                    # r3

    # Unified single degree-7 2-way Horner in r4, selecting s_i when pick_sin (ymm11) else c_i.
    vmovapd ymm5, [rip + .Lc16_v]
    vblendvpd ymm5, ymm5, [rip + .Ls15_v], ymm11 # p6
    vmovapd ymm6, [rip + .Lc18_v]
    vblendvpd ymm6, ymm6, [rip + .Ls17_v], ymm11 # p7

    vmovapd ymm7, [rip + .Lc12_v]
    vblendvpd ymm7, ymm7, [rip + .Ls11_v], ymm11 # p4
    vfmadd213pd ymm5, ymm3, ymm7                # pe = p4 + r4*p6
    vmovapd ymm8, [rip + .Lc14_v]
    vblendvpd ymm8, ymm8, [rip + .Ls13_v], ymm11 # p5
    vfmadd213pd ymm6, ymm3, ymm8                # po = p5 + r4*p7

    vmovapd ymm7, [rip + .Lc8_v]
    vblendvpd ymm7, ymm7, [rip + .Ls7_v], ymm11  # p2
    vfmadd213pd ymm5, ymm3, ymm7                # pe = p2 + r4*pe
    vmovapd ymm8, [rip + .Lc10_v]
    vblendvpd ymm8, ymm8, [rip + .Ls9_v], ymm11  # p3
    vfmadd213pd ymm6, ymm3, ymm8                # po = p3 + r4*po

    vmovapd ymm7, [rip + .Lc4_v]
    vblendvpd ymm7, ymm7, [rip + .Ls3_v], ymm11  # p0
    vfmadd213pd ymm5, ymm3, ymm7                # pe = p0 + r4*pe
    vmovapd ymm8, [rip + .Lc6_v]
    vblendvpd ymm8, ymm8, [rip + .Ls5_v], ymm11  # p1
    vfmadd213pd ymm6, ymm3, ymm8                # po = p1 + r4*po

    vfmadd231pd ymm5, ymm6, ymm2                # p = pe + rr*po

    # Cosine base & correction: h = -0.5*rr, t = 1 + h, c_corr = ((1 - t) + h) - r*rl.
    vmulpd  ymm2, ymm2, [rip + .Lnhalf_v]       # h
    vmovapd ymm8, [rip + .Lone_v]
    vaddpd  ymm6, ymm8, ymm2                    # t = 1 + h
    vsubpd  ymm7, ymm8, ymm6                    # 1 - t
    vaddpd  ymm7, ymm7, ymm2                    # (1 - t) + h
    vfnmadd231pd ymm7, ymm0, ymm1               # c_corr = (1 - t) + h - r*rl

    # Blend (base, mult, corr) by pick_sin (ymm11):
    #   base = pick_sin ? r : t
    #   mult = pick_sin ? r3 : r4
    #   corr = pick_sin ? rl : c_corr
    vblendvpd ymm6, ymm6, ymm0, ymm11           # base
    vblendvpd ymm3, ymm3, ymm4, ymm11           # mult
    vblendvpd ymm7, ymm7, ymm1, ymm11           # corr
    vfmadd231pd ymm7, ymm3, ymm5                # fma(mult, p, corr)
    vaddpd  ymm0, ymm6, ymm7                    # val
    vxorpd  ymm0, ymm0, ymm10                   # apply neg_mask

    vmovupd [rsi], ymm0
    add     rdi, 32
    add     rsi, 32
    sub     rdx, 4
    cmp     rdx, 4
    jae     .Lvec4
    jmp     .Ltail

.Lvec4_slow:
    mov     r8d, 4
.Lvec4_slow_loop:
    vmovsd  xmm0, [rdi]
    lea     r10, [rip + .Lvec4_slow_ret]
    jmp     .Lscalar
.Lvec4_slow_ret:
    vmovsd  [rsi], xmm0
    add     rdi, 8
    add     rsi, 8
    dec     r8d
    jnz     .Lvec4_slow_loop
    vbroadcastsd ymm15, [rip + .Lsign_bit]
    vbroadcastsd ymm14, [rip + .Llo_bound]
    vbroadcastsd ymm13, [rip + .Lhi_bound_m1]
    vbroadcastsd ymm12, [rip + .Lmagic]
    sub     rdx, 4
    cmp     rdx, 4
    jae     .Lvec4

.Ltail:
    test    rdx, rdx
    jz      .Ldone
.Ltail_loop:
    vmovsd  xmm0, [rdi]
    lea     r10, [rip + .Ltail_ret]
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

# ---------------------------------------------------------------------------
# Scalar fallback: xmm0 = x -> xmm0 = cos(x), returns via r10.
# Preserves rdi, rsi, rdx, r8. Uses stack for callee-saved rbx/r12 only in PH.
# ---------------------------------------------------------------------------
.Lscalar:
    vmovq   rax, xmm0
    mov     rcx, rax
    mov     r9, 0x7fffffffffffffff
    and     rcx, r9
    mov     r11, 0x3370000000000000     # 2^-200
    cmp     rcx, r11
    jb      .Lsc_one
    mov     r11, 0x7ff0000000000000     # inf
    cmp     rcx, r11
    jae     .Lsc_inf_nan
    mov     r11, 0x4130000000000000     # 2^20
    cmp     rcx, r11
    jae     .Lsc_ph

    # Medium |x| in [2^-200, 2^20): scalar 3-term Cody-Waite.
    vmovsd  xmm2, [rip + .Lmagic]
    vmovapd xmm1, xmm2
    vfmadd231sd xmm1, xmm0, [rip + .Linv_pi2]   # k_magic
    vsubsd  xmm2, xmm1, xmm2                    # k
    vmovq   r9, xmm1
    and     r9, 3                               # q in {0, 1, 2, 3}
    vfnmadd231sd xmm0, xmm2, [rip + .Lpi2_1]    # r1
    vxorpd  xmm3, xmm2, [rip + .Lsign_bit]      # -k
    vmulsd  xmm4, xmm3, [rip + .Lpi2_2]         # w
    vaddsd  xmm5, xmm0, xmm4                    # r_hi
    vsubsd  xmm6, xmm5, xmm0                    # v
    vsubsd  xmm7, xmm5, xmm6                    # r_hi - v
    vsubsd  xmm0, xmm0, xmm7
    vsubsd  xmm4, xmm4, xmm6
    vaddsd  xmm1, xmm0, xmm4                    # e
    vfnmadd231sd xmm1, xmm2, [rip + .Lpi2_3]    # r_lo
    vaddsd  xmm0, xmm5, xmm1                    # rh
    vsubsd  xmm5, xmm5, xmm0
    vaddsd  xmm1, xmm5, xmm1                    # rl
    jmp     .Lsc_eval

.Lsc_one:
    vmovsd  xmm0, [rip + .Lone]
    jmp     r10

.Lsc_inf_nan:
    je      .Lsc_inf
    vaddsd  xmm0, xmm0, xmm0                    # quiet sNaN + FE_INVALID
    jmp     r10
.Lsc_inf:
    vsubsd  xmm0, xmm0, xmm0                    # inf - inf = NaN + FE_INVALID
    jmp     r10

# 192-bit Payne-Hanek reduction for finite |x| >= 2^20.
# Input: rax = bits(x), rcx = bits(|x|). Output: xmm0 = rh, xmm1 = rl, r9 = q.
# Preserves rdi, rsi, rdx, r8, r10.
.Lsc_ph:
    push    rdx
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15

    mov     r14, rax                            # save original x bits (for sign)
    mov     r11, rcx
    shr     r11, 52
    sub     r11, 1013                           # p = e + 10 >= 30
    mov     r12, 0x000fffffffffffff
    and     rcx, r12
    mov     r12, 0x0010000000000000
    or      rcx, r12                            # m (53-bit significand) in rcx

    mov     rbx, r11
    shr     rbx, 6                              # idx = p >> 6
    lea     r12, [rip + .Ltwo_over_pi]
    lea     r12, [r12 + rbx*8]
    mov     r13, [r12]                          # w0
    mov     r15, [r12 + 8]                      # w1
    mov     rbx, [r12 + 16]                     # w2
    mov     rax, [r12 + 24]                     # w3

    and     r11d, 63                            # sh = p & 63
    jz      .Lph_aligned
    mov     r12, rcx                            # temporarily save m in r12
    mov     ecx, r11d                           # cl = sh
    shld    r13, r15, cl                        # c0
    shld    r15, rbx, cl                        # c1
    shld    rbx, rax, cl                        # c2
    mov     rcx, r12                            # restore m in rcx
.Lph_aligned:
    # c0=r13, c1=r15, c2=rbx, m=rcx.
    # p2_hi = hi(m * c2)
    mov     rax, rcx
    mul     rbx                                 # rdx:rax = m * c2
    mov     r11, rdx                            # p2_hi
    # p1 = m * c1 + p2_hi
    mov     rax, rcx
    mul     r15                                 # rdx:rax = m * c1
    add     rax, r11                            # p1_lo
    adc     rdx, 0                              # p1_hi
    mov     r15, rax                            # f1 = p1_lo
    mov     r11, rdx                            # p1_hi
    # p0_lo = lo(m * c0) + p1_hi
    imul    r13, rcx
    add     r13, r11                            # p0_lo

    mov     r9, r13
    shr     r9, 62                              # q in {0, 1, 2, 3}
    mov     rbx, 0x3fffffffffffffff
    and     r13, rbx                            # f0 (62 bits)
    xor     r11d, r11d                          # f_neg = 0
    mov     rax, 0x2000000000000000
    test    r13, rax
    jz      .Lph_norm
    inc     r9
    and     r9, 3
    mov     r11d, 1                             # f_neg = 1
    neg     r15
    adc     r13, 0
    neg     r13
    and     r13, rbx

.Lph_norm:
    test    r13, r13
    jz      .Lph_f0_zero
    lzcnt   rcx, r13                            # lz in [2, 63]
    mov     rax, r13
    shld    rax, r15, cl                        # top64
    shl     r15, cl                             # bot64
    mov     rbx, 1024
    sub     rbx, rcx                            # exp_hi = 1024 - lz
    mov     r12, 918
    sub     r12, rcx                            # exp_lo = 918 - lz
    jmp     .Lph_to_fp

.Lph_f0_zero:
    test    r15, r15
    jz      .Lph_zero
    lzcnt   rcx, r15                            # lz in [0, 63]
    mov     rax, r15
    shl     rax, cl                             # top64
    xor     r15d, r15d                          # bot64 = 0
    mov     rbx, 962
    sub     rbx, rcx                            # exp_hi = 962 - lz
    mov     r12, 856
    sub     r12, rcx                            # exp_lo = 856 - lz

.Lph_to_fp:
    mov     r13, rax
    shr     r13, 11
    mov     rcx, 0x000fffffffffffff
    and     r13, rcx
    shl     rbx, 52
    or      r13, rbx
    vmovq   xmm0, r13                           # f_hi

    # rem64 = (top64 << 53) | (bot64 >> 11); shift right 11 -> <= 53-bit signed int
    shl     rax, 53
    shr     r15, 11
    or      rax, r15
    shr     rax, 11
    vcvtsi2sd xmm1, xmm1, rax
    shl     r12, 52
    vmovq   xmm2, r12
    vmulsd  xmm1, xmm1, xmm2                    # f_lo
    jmp     .Lph_sign

.Lph_zero:
    vxorpd  xmm0, xmm0, xmm0
    vxorpd  xmm1, xmm1, xmm1

.Lph_sign:
    shr     r14, 63                             # neg
    xor     r11, r14                            # f_neg ^ neg
    jz      .Lph_no_fneg
    vxorpd  xmm0, xmm0, [rip + .Lsign_bit]
    vxorpd  xmm1, xmm1, [rip + .Lsign_bit]
.Lph_no_fneg:
    test    r14, r14
    jz      .Lph_mul_pi2
    neg     r9
    and     r9, 3

.Lph_mul_pi2:
    vmovsd  xmm2, [rip + .Lpi2_hi]
    vmovsd  xmm3, [rip + .Lpi2_lo]
    vmulsd  xmm4, xmm0, xmm2                    # rh0
    vmovapd xmm5, xmm0
    vfmsub213sd xmm5, xmm2, xmm4                # fma(f_hi, PI2_HI, -rh0)
    vmulsd  xmm6, xmm1, xmm2                    # f_lo * PI2_HI
    vfmadd231sd xmm6, xmm0, xmm3                # + f_hi * PI2_LO
    vaddsd  xmm5, xmm5, xmm6                    # rl0
    vaddsd  xmm0, xmm4, xmm5                    # rh
    vsubsd  xmm4, xmm4, xmm0
    vaddsd  xmm1, xmm4, xmm5                    # rl

    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rdx

# Shared scalar Taylor evaluation: xmm0 = rh, xmm1 = rl, r9 = q in {0, 1, 2, 3}.
.Lsc_eval:
    vmulsd  xmm2, xmm0, xmm0                    # r2_hi
    vmovapd xmm3, xmm0
    vfmsub213sd xmm3, xmm0, xmm2                # fma(rh, rh, -r2_hi)
    vaddsd  xmm4, xmm0, xmm0                    # 2*rh
    vfmadd231sd xmm3, xmm4, xmm1                # r2_lo
    vaddsd  xmm4, xmm2, xmm3                    # r2

    test    r9, 1
    jnz     .Lsc_eval_sin

    # Even quadrant: cos(r).
    vmovsd  xmm5, [rip + .Lc18]
    vfmadd213sd xmm5, xmm4, [rip + .Lc16]
    vfmadd213sd xmm5, xmm4, [rip + .Lc14]
    vfmadd213sd xmm5, xmm4, [rip + .Lc12]
    vfmadd213sd xmm5, xmm4, [rip + .Lc10]
    vfmadd213sd xmm5, xmm4, [rip + .Lc8]
    vfmadd213sd xmm5, xmm4, [rip + .Lc6]
    vfmadd213sd xmm5, xmm4, [rip + .Lc4]        # pc

    vmovsd  xmm6, [rip + .Lnhalf]
    vmovsd  xmm7, [rip + .Lone]
    vmulsd  xmm2, xmm2, xmm6                    # h_hi
    vmulsd  xmm3, xmm3, xmm6                    # h_lo
    vaddsd  xmm0, xmm7, xmm2                    # t = 1 + h_hi
    vsubsd  xmm1, xmm7, xmm0                    # 1 - t
    vaddsd  xmm1, xmm1, xmm2                    # e
    vaddsd  xmm1, xmm1, xmm3                    # e + h_lo
    vmulsd  xmm4, xmm4, xmm4                    # r4
    vfmadd231sd xmm1, xmm4, xmm5                # + r4 * pc
    vaddsd  xmm0, xmm0, xmm1                    # cr
    jmp     .Lsc_qsign

.Lsc_eval_sin:
    # Odd quadrant: sin(r).
    vmovsd  xmm5, [rip + .Ls17]
    vfmadd213sd xmm5, xmm4, [rip + .Ls15]
    vfmadd213sd xmm5, xmm4, [rip + .Ls13]
    vfmadd213sd xmm5, xmm4, [rip + .Ls11]
    vfmadd213sd xmm5, xmm4, [rip + .Ls9]
    vfmadd213sd xmm5, xmm4, [rip + .Ls7]
    vfmadd213sd xmm5, xmm4, [rip + .Ls5]
    vfmadd213sd xmm5, xmm4, [rip + .Ls3]        # ps

    vmulsd  xmm4, xmm0, xmm2                    # r3_hi
    vmovapd xmm6, xmm0
    vfmsub213sd xmm6, xmm2, xmm4                # fma(rh, r2_hi, -r3_hi)
    vfmadd231sd xmm6, xmm0, xmm3                # + rh * r2_lo
    vfmadd231sd xmm6, xmm1, xmm2                # r3_lo
    vmulsd  xmm6, xmm6, [rip + .Ls3]            # r3_lo * s3
    vfmadd231sd xmm6, xmm4, xmm5                # fma(r3_hi, ps, r3_lo*s3)
    vaddsd  xmm1, xmm1, xmm6
    vaddsd  xmm0, xmm0, xmm1                    # sr

.Lsc_qsign:
    inc     r9
    test    r9, 2
    jz      .Lsc_ret
    vxorpd  xmm0, xmm0, [rip + .Lsign_bit]
.Lsc_ret:
    jmp     r10

# ---------------------------------------------------------------------------
# Read-only constants and 2/pi Payne-Hanek table.
# ---------------------------------------------------------------------------
.section .rodata
.p2align 5
.Linv_pi2_v: .quad 0x3fe45f306dc9c883, 0x3fe45f306dc9c883, 0x3fe45f306dc9c883, 0x3fe45f306dc9c883
.Lpi2_1_v:   .quad 0x3ff921fb54400000, 0x3ff921fb54400000, 0x3ff921fb54400000, 0x3ff921fb54400000
.Lpi2_2_v:   .quad 0x3dd0b4611a600000, 0x3dd0b4611a600000, 0x3dd0b4611a600000, 0x3dd0b4611a600000
.Lpi2_3_v:   .quad 0x3ba3198a2e037073, 0x3ba3198a2e037073, 0x3ba3198a2e037073, 0x3ba3198a2e037073
.Lint1_v:    .quad 1, 1, 1, 1
.Ls3_v:      .quad 0xbfc5555555555555, 0xbfc5555555555555, 0xbfc5555555555555, 0xbfc5555555555555
.Ls5_v:      .quad 0x3f81111111111111, 0x3f81111111111111, 0x3f81111111111111, 0x3f81111111111111
.Ls7_v:      .quad 0xbf2a01a01a01a01a, 0xbf2a01a01a01a01a, 0xbf2a01a01a01a01a, 0xbf2a01a01a01a01a
.Ls9_v:      .quad 0x3ec71de3a556c734, 0x3ec71de3a556c734, 0x3ec71de3a556c734, 0x3ec71de3a556c734
.Ls11_v:     .quad 0xbe5ae64567f544e4, 0xbe5ae64567f544e4, 0xbe5ae64567f544e4, 0xbe5ae64567f544e4
.Ls13_v:     .quad 0x3de6124613a86d09, 0x3de6124613a86d09, 0x3de6124613a86d09, 0x3de6124613a86d09
.Ls15_v:     .quad 0xbd6ae7f3e733b81f, 0xbd6ae7f3e733b81f, 0xbd6ae7f3e733b81f, 0xbd6ae7f3e733b81f
.Ls17_v:     .quad 0x3ce952c77030ad4a, 0x3ce952c77030ad4a, 0x3ce952c77030ad4a, 0x3ce952c77030ad4a
.Lc4_v:      .quad 0x3fa5555555555555, 0x3fa5555555555555, 0x3fa5555555555555, 0x3fa5555555555555
.Lc6_v:      .quad 0xbf56c16c16c16c17, 0xbf56c16c16c16c17, 0xbf56c16c16c16c17, 0xbf56c16c16c16c17
.Lc8_v:      .quad 0x3efa01a01a01a01a, 0x3efa01a01a01a01a, 0x3efa01a01a01a01a, 0x3efa01a01a01a01a
.Lc10_v:     .quad 0xbe927e4fb7789f5c, 0xbe927e4fb7789f5c, 0xbe927e4fb7789f5c, 0xbe927e4fb7789f5c
.Lc12_v:     .quad 0x3e21eed8eff8d898, 0x3e21eed8eff8d898, 0x3e21eed8eff8d898, 0x3e21eed8eff8d898
.Lc14_v:     .quad 0xbda93974a8c07c9d, 0xbda93974a8c07c9d, 0xbda93974a8c07c9d, 0xbda93974a8c07c9d
.Lc16_v:     .quad 0x3d2ae7f3e733b81f, 0x3d2ae7f3e733b81f, 0x3d2ae7f3e733b81f, 0x3d2ae7f3e733b81f
.Lc18_v:     .quad 0xbca6827863b97d97, 0xbca6827863b97d97, 0xbca6827863b97d97, 0xbca6827863b97d97
.Lnhalf_v:   .quad 0xbfe0000000000000, 0xbfe0000000000000, 0xbfe0000000000000, 0xbfe0000000000000
.Lone_v:     .quad 0x3ff0000000000000, 0x3ff0000000000000, 0x3ff0000000000000, 0x3ff0000000000000

.p2align 4
.Lsign_bit:    .quad 0x8000000000000000, 0x8000000000000000
.Llo_bound:    .quad 0x3370000000000000
.Lhi_bound_m1: .quad 0x412fffffffffffff
.Lmagic:       .quad 0x4338000000000000
.Linv_pi2:     .quad 0x3fe45f306dc9c883
.Lpi2_1:       .quad 0x3ff921fb54400000
.Lpi2_2:       .quad 0x3dd0b4611a600000
.Lpi2_3:       .quad 0x3ba3198a2e037073
.Lpi2_hi:      .quad 0x3ff921fb54442d18
.Lpi2_lo:      .quad 0x3c91a62633145c07
.Lnhalf:       .quad 0xbfe0000000000000
.Lone:         .quad 0x3ff0000000000000
.Ls3:          .quad 0xbfc5555555555555
.Ls5:          .quad 0x3f81111111111111
.Ls7:          .quad 0xbf2a01a01a01a01a
.Ls9:          .quad 0x3ec71de3a556c734
.Ls11:         .quad 0xbe5ae64567f544e4
.Ls13:         .quad 0x3de6124613a86d09
.Ls15:         .quad 0xbd6ae7f3e733b81f
.Ls17:         .quad 0x3ce952c77030ad4a
.Lc4:          .quad 0x3fa5555555555555
.Lc6:          .quad 0xbf56c16c16c16c17
.Lc8:          .quad 0x3efa01a01a01a01a
.Lc10:         .quad 0xbe927e4fb7789f5c
.Lc12:         .quad 0x3e21eed8eff8d898
.Lc14:         .quad 0xbda93974a8c07c9d
.Lc16:         .quad 0x3d2ae7f3e733b81f
.Lc18:         .quad 0xbca6827863b97d97

.p2align 3
.Ltwo_over_pi:
    .quad   0x0000000000000000
    .quad   0xa2f9836e4e441529, 0xfc2757d1f534ddc0, 0xdb6295993c439041
    .quad   0xfe5163abdebbc561, 0xb7246e3a424dd2e0, 0x06492eea09d1921c
    .quad   0xfe1deb1cb129a73e, 0xe88235f52ebb4484, 0xe99c7026b45f7e41
    .quad   0x3991d639835339f4, 0x9c845f8bbdf9283b, 0x1ff897ffde05980f
    .quad   0xef2f118b5a0a6d1f, 0x6d367ecf27cb09b7, 0x4f463f669e5fea2d
    .quad   0x7527bac7ebe5f17b, 0x3d0739f78a5292ea, 0x6bfb5fb11f8d5d08
    .quad   0x56033046fc7b6bab, 0xf0cfbc209af4361d

.section .note.GNU-stack,"",@progbits
