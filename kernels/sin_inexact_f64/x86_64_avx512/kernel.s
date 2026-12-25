.intel_syntax noprefix
# void sin_inexact_f64(const double *x, double *out, size_t n);
#
# rdi = x, rsi = out, rdx = n. out[i] = sin(x[i]) within 1 ULP.
#
# Clean-room AVX-512 (x86-64-v4) IEEE-754 double-precision sine with no
# dependency on any C library.
#   - Fast path (|x| == 0 or 2^-200 <= |x| < 2^20): 3-term Cody-Waite
#     reduction mod pi/2 with Knuth TwoSum compensation into (rh, rl),
#     degree-17 sine and degree-18 cosine Taylor polynomials (2-way Horner in
#     r^4), then opmask-based quadrant selection via vblendmpd with exact
#     -0.0 sign preservation folded into the quadrant sign mask. Processes
#     8 elements (1 ZMM vector) per iteration with hot constants held in
#     zmm16..zmm26 and embedded {1to8} broadcasts for polynomial coefficients.
#   - Slow path: exact 192-bit Payne-Hanek range reduction for |x| >= 2^20
#     (up to DBL_MAX), exact x with FE_UNDERFLOW for nonzero subnormals,
#     exact x with no flags for tiny normals and +/-0.0, NaN + FE_INVALID
#     for +/-inf, and quieted NaN for NaN.

.text
.globl sin_inexact_f64
.type sin_inexact_f64, @function
.p2align 6
sin_inexact_f64:
    vbroadcastsd zmm16, [rip + .Lsign_bit]
    vbroadcastsd zmm17, [rip + .Llo_bound]
    vbroadcastsd zmm18, [rip + .Lhi_bound_m1]
    vbroadcastsd zmm19, [rip + .Lmagic]
    vbroadcastsd zmm20, [rip + .Linv_pi2]
    vbroadcastsd zmm21, [rip + .Lpi2_1]
    vbroadcastsd zmm22, [rip + .Lpi2_2]
    vbroadcastsd zmm23, [rip + .Lpi2_3]
    vbroadcastsd zmm24, [rip + .Lnhalf]
    vbroadcastsd zmm25, [rip + .Lone]
    vbroadcastsd zmm26, [rip + .Lint1]

    cmp     rdx, 8
    jb      .Ltail

.p2align 6
.Lvec8:
    vmovupd zmm0, [rdi]                 # x

    # Fast path iff ax == 0 or 2^-200 <= ax < 2^20.
    vpandnq zmm1, zmm16, zmm0           # ax
    vpcmpuq k2, zmm1, zmm18, 6          # ax >= 2^20 (includes inf, NaN)
    vpcmpuq k3, zmm17, zmm1, 6          # ax < 2^-200
    vptestmq k4, zmm1, zmm1             # nz = (ax != 0)
    kandw   k3, k3, k4
    kortestw k2, k3
    jnz     .Lvec8_slow

    # zero_sign = (~nz) & x, preserves sin(-0.0) == -0.0 via neg_mask.
    knotw   k4, k4
    vmovdqa64 zmm10{k4}{z}, zmm0        # zero_sign

    # k_magic = fma(x, 2/pi, MAGIC); k = k_magic - MAGIC.
    vmovapd zmm1, zmm19
    vfmadd231pd zmm1, zmm0, zmm20       # k_magic
    vsubpd  zmm2, zmm1, zmm19           # k

    # Quadrant masks for sin:
    #   k1    = pick_cos = (k_magic & 1) != 0
    #   zmm10 = neg_mask = ((k_magic << 62) & SIGN_BIT) | zero_sign
    vptestmq k1, zmm1, zmm26
    vpsllq  zmm3, zmm1, 62
    vpandq  zmm3, zmm3, zmm16
    vporq   zmm10, zmm10, zmm3

    # 3-term Cody-Waite with Knuth TwoSum into (r=zmm0, rl=zmm1).
    vfnmadd231pd zmm0, zmm2, zmm21              # r1
    vpxorq  zmm3, zmm2, zmm16                   # -k
    vmulpd  zmm4, zmm3, zmm22                   # w
    vaddpd  zmm5, zmm0, zmm4                    # r2
    vsubpd  zmm6, zmm5, zmm0                    # v
    vsubpd  zmm7, zmm5, zmm6                    # r2 - v
    vsubpd  zmm0, zmm0, zmm7
    vsubpd  zmm4, zmm4, zmm6
    vaddpd  zmm1, zmm0, zmm4                    # e2
    vfnmadd231pd zmm1, zmm2, zmm23              # r_lo
    vaddpd  zmm0, zmm5, zmm1                    # r
    vsubpd  zmm5, zmm5, zmm0
    vaddpd  zmm1, zmm5, zmm1                    # rl

    # Powers: rr=zmm2, r4=zmm3, r3=zmm4.
    vmulpd  zmm2, zmm0, zmm0                    # rr
    vmulpd  zmm3, zmm2, zmm2                    # r4
    vmulpd  zmm4, zmm0, zmm2                    # r3

    # Unified single degree-7 2-way Horner in r4, selecting c_i when k1 (pick_cos) else s_i.
    vbroadcastsd zmm5, [rip + .Ls15]
    vblendmpd zmm5{k1}, zmm5, [rip + .Lc16]{1to8} # p6
    vbroadcastsd zmm6, [rip + .Ls17]
    vblendmpd zmm6{k1}, zmm6, [rip + .Lc18]{1to8} # p7

    vbroadcastsd zmm7, [rip + .Ls11]
    vblendmpd zmm7{k1}, zmm7, [rip + .Lc12]{1to8} # p4
    vfmadd213pd zmm5, zmm3, zmm7                  # pe = p4 + r4*p6
    vbroadcastsd zmm8, [rip + .Ls13]
    vblendmpd zmm8{k1}, zmm8, [rip + .Lc14]{1to8} # p5
    vfmadd213pd zmm6, zmm3, zmm8                  # po = p5 + r4*p7

    vbroadcastsd zmm7, [rip + .Ls7]
    vblendmpd zmm7{k1}, zmm7, [rip + .Lc8]{1to8}  # p2
    vfmadd213pd zmm5, zmm3, zmm7                  # pe = p2 + r4*pe
    vbroadcastsd zmm8, [rip + .Ls9]
    vblendmpd zmm8{k1}, zmm8, [rip + .Lc10]{1to8} # p3
    vfmadd213pd zmm6, zmm3, zmm8                  # po = p3 + r4*po

    vbroadcastsd zmm7, [rip + .Ls3]
    vblendmpd zmm7{k1}, zmm7, [rip + .Lc4]{1to8}  # p0
    vfmadd213pd zmm5, zmm3, zmm7                  # pe = p0 + r4*pe
    vbroadcastsd zmm8, [rip + .Ls5]
    vblendmpd zmm8{k1}, zmm8, [rip + .Lc6]{1to8}  # p1
    vfmadd213pd zmm6, zmm3, zmm8                  # po = p1 + r4*po

    vfmadd231pd zmm5, zmm6, zmm2                # p = pe + rr*po

    # Cosine base & correction.
    vmulpd  zmm2, zmm2, zmm24                   # h = -0.5*rr
    vaddpd  zmm6, zmm25, zmm2                   # t = 1 + h
    vsubpd  zmm7, zmm25, zmm6                   # 1 - t
    vaddpd  zmm7, zmm7, zmm2                    # (1 - t) + h
    vfnmadd231pd zmm7, zmm0, zmm1               # c_corr = (1 - t) + h - r*rl

    # Blend (base, mult, corr) by k1 (pick_cos):
    vblendmpd zmm6{k1}, zmm0, zmm6              # base = pick_cos ? t : r
    vblendmpd zmm3{k1}, zmm4, zmm3              # mult = pick_cos ? r4 : r3
    vblendmpd zmm7{k1}, zmm1, zmm7              # corr = pick_cos ? c_corr : rl
    vfmadd231pd zmm7, zmm3, zmm5                # fma(mult, p, corr)
    vaddpd  zmm0, zmm6, zmm7                    # val
    vpxorq  zmm0, zmm0, zmm10                   # apply neg_mask (incl. zero_sign)

    vmovupd [rsi], zmm0
    add     rdi, 64
    add     rsi, 64
    sub     rdx, 8
    cmp     rdx, 8
    jae     .Lvec8
    jmp     .Ltail

.Lvec8_slow:
    mov     r8d, 8
.Lvec8_slow_loop:
    vmovsd  xmm0, [rdi]
    lea     r10, [rip + .Lvec8_slow_ret]
    jmp     .Lscalar
.Lvec8_slow_ret:
    vmovsd  [rsi], xmm0
    add     rdi, 8
    add     rsi, 8
    dec     r8d
    jnz     .Lvec8_slow_loop
    sub     rdx, 8
    cmp     rdx, 8
    jae     .Lvec8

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
# Scalar fallback: xmm0 = x -> xmm0 = sin(x), returns via r10.
# Preserves rdi, rsi, rdx, r8, zmm16..zmm26.
# ---------------------------------------------------------------------------
.Lscalar:
    vmovq   rax, xmm0
    mov     rcx, rax
    movabs  r9, 0x7fffffffffffffff
    and     rcx, r9
    test    rcx, rcx
    jz      .Lsc_ret                            # +/-0.0 -> +/-0.0 (no flags)
    movabs  r11, 0x0010000000000000             # 2^-1022
    cmp     rcx, r11
    jb      .Lsc_subnormal
    movabs  r11, 0x3370000000000000             # 2^-200
    cmp     rcx, r11
    jb      .Lsc_ret                            # tiny normal: sin(x) == x (no flags)
    movabs  r11, 0x7ff0000000000000             # inf
    cmp     rcx, r11
    jae     .Lsc_inf_nan
    movabs  r11, 0x4130000000000000             # 2^20
    cmp     rcx, r11
    jae     .Lsc_ph

    # Medium |x| in [2^-200, 2^20): scalar 3-term Cody-Waite.
    vmovsd  xmm2, [rip + .Lmagic]
    vmovapd xmm1, xmm2
    vfmadd231sd xmm1, xmm0, [rip + .Linv_pi2]   # k_magic
    vsubsd  xmm2, xmm1, xmm2                    # k
    vmovq   r9, xmm1
    and     r9, 3                               # q
    vfnmadd231sd xmm0, xmm2, [rip + .Lpi2_1]    # r1
    vxorpd  xmm3, xmm2, [rip + .Lsign_bit]      # -k
    vmulsd  xmm4, xmm3, [rip + .Lpi2_2]         # w
    vaddsd  xmm5, xmm0, xmm4                    # r_hi
    vsubsd  xmm6, xmm5, xmm0                    # v
    vsubsd  xmm7, xmm5, xmm6
    vsubsd  xmm0, xmm0, xmm7
    vsubsd  xmm4, xmm4, xmm6
    vaddsd  xmm1, xmm0, xmm4                    # e
    vfnmadd231sd xmm1, xmm2, [rip + .Lpi2_3]    # r_lo
    vaddsd  xmm0, xmm5, xmm1                    # rh
    vsubsd  xmm5, xmm5, xmm0
    vaddsd  xmm1, xmm5, xmm1                    # rl
    jmp     .Lsc_eval

.Lsc_subnormal:
    vmulsd  xmm1, xmm0, xmm0
    jmp     r10

.Lsc_inf_nan:
    je      .Lsc_inf
    vaddsd  xmm0, xmm0, xmm0
    jmp     r10
.Lsc_inf:
    vsubsd  xmm0, xmm0, xmm0
    jmp     r10

# 192-bit Payne-Hanek reduction for finite |x| >= 2^20.
.Lsc_ph:
    push    rdx
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15

    mov     r14, rax
    mov     r11, rcx
    shr     r11, 52
    sub     r11, 1013
    movabs  r12, 0x000fffffffffffff
    and     rcx, r12
    movabs  r12, 0x0010000000000000
    or      rcx, r12

    mov     rbx, r11
    shr     rbx, 6
    lea     r12, [rip + .Ltwo_over_pi]
    lea     r12, [r12 + rbx*8]
    mov     r13, [r12]
    mov     r15, [r12 + 8]
    mov     rbx, [r12 + 16]
    mov     rax, [r12 + 24]

    and     r11d, 63
    jz      .Lph_aligned
    mov     r12, rcx
    mov     ecx, r11d
    shld    r13, r15, cl
    shld    r15, rbx, cl
    shld    rbx, rax, cl
    mov     rcx, r12
.Lph_aligned:
    mov     rax, rcx
    mul     rbx
    mov     r11, rdx
    mov     rax, rcx
    mul     r15
    add     rax, r11
    adc     rdx, 0
    mov     r15, rax
    mov     r11, rdx
    imul    r13, rcx
    add     r13, r11

    mov     r9, r13
    shr     r9, 62
    movabs  rbx, 0x3fffffffffffffff
    and     r13, rbx
    xor     r11d, r11d
    movabs  rax, 0x2000000000000000
    test    r13, rax
    jz      .Lph_norm
    inc     r9
    and     r9, 3
    mov     r11d, 1
    neg     r15
    adc     r13, 0
    neg     r13
    and     r13, rbx

.Lph_norm:
    test    r13, r13
    jz      .Lph_f0_zero
    lzcnt   rcx, r13
    mov     rax, r13
    shld    rax, r15, cl
    shl     r15, cl
    mov     rbx, 1024
    sub     rbx, rcx
    mov     r12, 918
    sub     r12, rcx
    jmp     .Lph_to_fp

.Lph_f0_zero:
    test    r15, r15
    jz      .Lph_zero
    lzcnt   rcx, r15
    mov     rax, r15
    shl     rax, cl
    xor     r15d, r15d
    mov     rbx, 962
    sub     rbx, rcx
    mov     r12, 856
    sub     r12, rcx

.Lph_to_fp:
    mov     r13, rax
    shr     r13, 11
    movabs  rcx, 0x000fffffffffffff
    and     r13, rcx
    shl     rbx, 52
    or      r13, rbx
    vmovq   xmm0, r13

    shl     rax, 53
    shr     r15, 11
    or      rax, r15
    shr     rax, 11
    vcvtsi2sd xmm1, xmm1, rax
    shl     r12, 52
    vmovq   xmm2, r12
    vmulsd  xmm1, xmm1, xmm2
    jmp     .Lph_sign

.Lph_zero:
    vxorpd  xmm0, xmm0, xmm0
    vxorpd  xmm1, xmm1, xmm1

.Lph_sign:
    shr     r14, 63
    xor     r11, r14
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
    vmulsd  xmm4, xmm0, xmm2
    vmovapd xmm5, xmm0
    vfmsub213sd xmm5, xmm2, xmm4
    vmulsd  xmm6, xmm1, xmm2
    vfmadd231sd xmm6, xmm0, xmm3
    vaddsd  xmm5, xmm5, xmm6
    vaddsd  xmm0, xmm4, xmm5
    vsubsd  xmm4, xmm4, xmm0
    vaddsd  xmm1, xmm4, xmm5

    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rdx

.Lsc_eval:
    vmulsd  xmm2, xmm0, xmm0
    vmovapd xmm3, xmm0
    vfmsub213sd xmm3, xmm0, xmm2
    vaddsd  xmm4, xmm0, xmm0
    vfmadd231sd xmm3, xmm4, xmm1
    vaddsd  xmm4, xmm2, xmm3

    test    r9, 1
    jnz     .Lsc_eval_cos

    vmovsd  xmm5, [rip + .Ls17]
    vfmadd213sd xmm5, xmm4, [rip + .Ls15]
    vfmadd213sd xmm5, xmm4, [rip + .Ls13]
    vfmadd213sd xmm5, xmm4, [rip + .Ls11]
    vfmadd213sd xmm5, xmm4, [rip + .Ls9]
    vfmadd213sd xmm5, xmm4, [rip + .Ls7]
    vfmadd213sd xmm5, xmm4, [rip + .Ls5]
    vfmadd213sd xmm5, xmm4, [rip + .Ls3]

    vmulsd  xmm4, xmm0, xmm2
    vmovapd xmm6, xmm0
    vfmsub213sd xmm6, xmm2, xmm4
    vfmadd231sd xmm6, xmm0, xmm3
    vfmadd231sd xmm6, xmm1, xmm2
    vmulsd  xmm6, xmm6, [rip + .Ls3]
    vfmadd231sd xmm6, xmm4, xmm5
    vaddsd  xmm1, xmm1, xmm6
    vaddsd  xmm0, xmm0, xmm1
    jmp     .Lsc_qsign

.Lsc_eval_cos:
    vmovsd  xmm5, [rip + .Lc18]
    vfmadd213sd xmm5, xmm4, [rip + .Lc16]
    vfmadd213sd xmm5, xmm4, [rip + .Lc14]
    vfmadd213sd xmm5, xmm4, [rip + .Lc12]
    vfmadd213sd xmm5, xmm4, [rip + .Lc10]
    vfmadd213sd xmm5, xmm4, [rip + .Lc8]
    vfmadd213sd xmm5, xmm4, [rip + .Lc6]
    vfmadd213sd xmm5, xmm4, [rip + .Lc4]

    vmovsd  xmm6, [rip + .Lnhalf]
    vmovsd  xmm7, [rip + .Lone]
    vmulsd  xmm2, xmm2, xmm6
    vmulsd  xmm3, xmm3, xmm6
    vaddsd  xmm0, xmm7, xmm2
    vsubsd  xmm1, xmm7, xmm0
    vaddsd  xmm1, xmm1, xmm2
    vaddsd  xmm1, xmm1, xmm3
    vmulsd  xmm4, xmm4, xmm4
    vfmadd231sd xmm1, xmm4, xmm5
    vaddsd  xmm0, xmm0, xmm1

.Lsc_qsign:
    test    r9, 2
    jz      .Lsc_ret
    vxorpd  xmm0, xmm0, [rip + .Lsign_bit]
.Lsc_ret:
    jmp     r10

.size sin_inexact_f64, .-sin_inexact_f64

.section .rodata
.p2align 4
.Lsign_bit:    .quad 0x8000000000000000, 0x8000000000000000
.Llo_bound:    .quad 0x3370000000000000
.Lhi_bound_m1: .quad 0x412fffffffffffff
.Lmagic:       .quad 0x4338000000000000
.Lint1:        .quad 1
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
