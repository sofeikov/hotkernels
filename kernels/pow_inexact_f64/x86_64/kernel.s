.intel_syntax noprefix
# void pow_inexact_f64(const double *x, const double *y, double *out, size_t n);
#
# rdi = x, rsi = y, rdx = out, rcx = n.  out[i] = x[i] ** y[i] within 1 ULP.
#
# Clean-room IEEE-754 float64 general power using a 128-entry read-only table
# for log2(x) with Sterbenz-exact u = m - c_i, double-double r = u / c_i,
# degree-9 polynomial for log2(1+r), FMA TwoProd y * (L_hi + L_lo), TwoSum
# fractional reduction, and degree-14 exp(z) reconstruction.
#
# Main loop processes 4 elements per AVX2 vector using vgatherqpd for the
# 3 KB L1-resident table (inv_c, log_hi, log_lo). Loads x and y before storing
# out so out may alias x safely and close-placement stalls are avoided.
#
# Scalar fallback .Lscalar handles all IEEE-754 special values and matches
# Linux glibc sNaN semantics: sNaN in either operand returns qNaN + FE_INVALID
# even for pow(sNaN, 0.0) and pow(1.0, sNaN), while qNaN gives 1.0.

.text
.globl pow_inexact_f64
.type pow_inexact_f64, @function
.p2align 4
pow_inexact_f64:
    lea     r8, [rip + .Ltbl_inv_c]
    lea     r9, [rip + .Ltbl_log_hi]
    lea     r11, [rip + .Ltbl_log_lo]

    cmp     rcx, 4
    jb      .Ltail

# ---------------------------------------------------------------------------
# Main loop: 4 elements per AVX2 vector.
# ---------------------------------------------------------------------------
.p2align 4
.Lvec4:
    vmovupd ymm0, [rdi]                     # x
    vmovupd ymm1, [rsi]                     # y

    # Check all 4 lanes: x normal positive (0x0010... <= xb < 0x7ff0...)
    # and |y| < 2^30 (0x41d0...).
    vpsubq   ymm2, ymm0, [rip + .Lnorm_min_v]
    vpxor    ymm2, ymm2, [rip + .Lsign_v]
    vpcmpgtq ymm2, ymm2, [rip + .Lnorm_span_biased_v]

    vandpd   ymm3, ymm1, [rip + .Labs_v]
    vpcmpgtq ymm3, ymm3, [rip + .Ly_max_v]      # both positive (MSB 0) -> signed == unsigned
    vpor     ymm2, ymm2, ymm3
    vptest   ymm2, ymm2
    jnz      .Lvec4_slow

    # Decompose x = m * 2^e, rounded bin idx in [0, 127].
    vpsrlq   ymm4, ymm0, 52
    vpsubq   ymm4, ymm4, [rip + .Lbias_v]       # e (int64)
    vpand    ymm5, ymm0, [rip + .Lmant_v]       # frac
    vpor     ymm6, ymm5, [rip + .Lone_bits_v]   # m (double in [1, 2))
    vpaddq   ymm5, ymm5, [rip + .Lhalf_bin_v]
    vpsrlq   ymm5, ymm5, 45                     # idx in [0, 128]

    # Handle wrap idx == 128 -> idx = 0, e += 1, m *= 0.5.
    vpcmpeqq ymm7, ymm5, [rip + .L128_v]
    vpandn   ymm5, ymm7, ymm5                   # idx (0 when wrapped)
    vpsubq   ymm4, ymm4, ymm7                   # e += 1 (since mask is -1)
    vpxor    ymm8, ymm8, ymm8
    vpand    ymm8, ymm7, [rip + .Lexp_step_v]   # 0x0010... when wrapped
    vpsubq   ymm6, ymm6, ymm8                   # m *= 0.5 when wrapped

    # Exact c = 1 + idx/128 (no table load).
    vpsllq   ymm8, ymm5, 45
    vpor     ymm8, ymm8, [rip + .Lone_bits_v]   # c (double)

    # Convert e (int64 in [-1022, 1024]) to double via magic bias 2^52 + 2^51.
    vpaddq   ymm4, ymm4, [rip + .Lcvte_magic_v]
    vsubpd   ymm4, ymm4, [rip + .Lcvte_bias_v]  # e (double)

    # Gather inv_c, log_hi, log_lo (3 KB L1-resident table).
    vpcmpeqq ymm15, ymm15, ymm15
    vgatherqpd ymm9,  [r8  + ymm5 * 8], ymm15   # inv_c
    vpcmpeqq ymm15, ymm15, ymm15
    vgatherqpd ymm10, [r9  + ymm5 * 8], ymm15   # log_hi
    vpcmpeqq ymm15, ymm15, ymm15
    vgatherqpd ymm11, [r11 + ymm5 * 8], ymm15   # log_lo

    # Exact subtraction u = m - c (Sterbenz lemma) and 106-bit r = u / c.
    vsubpd   ymm6, ymm6, ymm8                   # u
    vmulpd   ymm12, ymm6, ymm9                  # r_hi = u * inv_c
    vfnmadd231pd ymm6, ymm12, ymm8              # u - r_hi * c
    vmulpd   ymm13, ymm6, ymm9                  # r_lo

    # Compute r2 and 2-way Horner for c3..c9 in r2 while preparing t1.
    vmulpd       ymm8, ymm12, ymm12             # r2
    vbroadcastsd ymm14, [rip + .Llc9]
    vbroadcastsd ymm15, [rip + .Llc8]
    vfmadd213pd  ymm14, ymm8, [rip + .Llc7_v]   # even = c7 + c9*r2
    vfmadd213pd  ymm15, ymm8, [rip + .Llc6_v]   # odd  = c6 + c8*r2
    vfmadd213pd  ymm14, ymm8, [rip + .Llc5_v]   # even = c5 + even*r2
    vfmadd213pd  ymm15, ymm8, [rip + .Llc4_v]   # odd  = c4 + odd*r2
    vfmadd213pd  ymm14, ymm8, [rip + .Llc3_v]   # even = c3 + even*r2
    vfmadd231pd  ymm14, ymm15, ymm12            # p = even + r_hi*odd

    # t1 = r * C1 = (t1h, t1l)
    vbroadcastsd ymm15, [rip + .Lc1_hi]
    vmulpd       ymm6, ymm12, ymm15             # t1h
    vmovapd      ymm7, ymm12
    vfmsub213pd  ymm7, ymm15, ymm6              # fma(r_hi, C1_HI, -t1h)
    vfmadd231pd  ymm7, ymm12, [rip + .Lc1_lo_v] # + r_hi * C1_LO
    vfmadd231pd  ymm7, ymm13, ymm15             # + r_lo * C1_HI (= t1l)

    # t2 = r^2 * (C2 + r*p) = (t2h, t2l)
    vbroadcastsd ymm15, [rip + .Lc2_hi]
    vmulpd       ymm9, ymm8, ymm15              # t2h
    vmovapd      ymm13, ymm8
    vfmsub213pd  ymm13, ymm15, ymm9             # fma(r2, C2_HI, -t2h)
    vfmadd231pd  ymm13, ymm8, [rip + .Lc2_lo_v] # + r2 * C2_LO
    vmulpd       ymm8, ymm8, ymm12              # r3
    vfmadd231pd  ymm13, ymm8, ymm14             # + r3 * p (= t2l)

    # FastTwoSum(t1h, t2h) + (t1l + t2l) -> (s_hi, s_lo)  [|t1h| >= |t2h|]
    vaddpd  ymm14, ymm6, ymm9                   # sh
    vsubpd  ymm6, ymm6, ymm14                   # t1h - sh
    vaddpd  ymm6, ymm6, ymm9                    # (t1h - sh) + t2h
    vaddpd  ymm7, ymm7, ymm13                   # t1l + t2l
    vaddpd  ymm7, ymm6, ymm7                    # sl
    vaddpd  ymm12, ymm14, ymm7                  # s_hi
    vsubpd  ymm14, ymm14, ymm12
    vaddpd  ymm13, ymm14, ymm7                  # s_lo

    # B_hi = e + log_hi (exact); TwoSum(b_hi, s_hi) + (log_lo + s_lo) -> (L_hi, L_lo)
    vaddpd  ymm4, ymm4, ymm10                   # b_hi
    vaddpd  ymm14, ymm4, ymm12                  # sh
    vsubpd  ymm15, ymm14, ymm4                  # v
    vsubpd  ymm8, ymm14, ymm15
    vsubpd  ymm4, ymm4, ymm8
    vsubpd  ymm12, ymm12, ymm15
    vaddpd  ymm4, ymm4, ymm12
    vaddpd  ymm11, ymm11, ymm13                 # log_lo + s_lo
    vaddpd  ymm11, ymm4, ymm11                  # sl
    vaddpd  ymm2, ymm14, ymm11                  # L_hi
    vsubpd  ymm14, ymm14, ymm2
    vaddpd  ymm3, ymm14, ymm11                  # L_lo

    # TwoProd: p_hi = y * L_hi; check |p_hi| > 1020.0 -> slow path.
    vmulpd   ymm4, ymm1, ymm2                   # p_hi
    vandpd   ymm5, ymm4, [rip + .Labs_v]
    vpcmpgtq ymm5, ymm5, [rip + .Lp_max_v]      # |p_hi| > 1020.0
    vptest   ymm5, ymm5
    jnz      .Lvec4_slow

    vmovapd     ymm5, ymm1
    vfmsub213pd ymm5, ymm2, ymm4                # fma(y, L_hi, -p_hi)
    vfmadd231pd ymm5, ymm1, ymm3                # p_lo

    # k_magic = p_hi + MAGIC_BIAS; k = k_magic - MAGIC_BIAS; scale = k_magic << 52.
    vbroadcastsd ymm15, [rip + .Lmagic_bias]
    vaddpd       ymm2, ymm4, ymm15              # k_magic
    vsubpd       ymm3, ymm2, ymm15              # k (double)
    vpsllq       ymm2, ymm2, 52                 # scale = 2^k

    # TwoSum(p_hi - k, p_lo) -> (f_hi, f_lo)
    vsubpd  ymm4, ymm4, ymm3                    # f0
    vaddpd  ymm6, ymm4, ymm5                    # f_hi
    vsubpd  ymm7, ymm6, ymm4                    # v
    vsubpd  ymm8, ymm6, ymm7
    vsubpd  ymm4, ymm4, ymm8
    vsubpd  ymm5, ymm5, ymm7
    vaddpd  ymm7, ymm4, ymm5                    # f_lo

    # z = (f_hi, f_lo) * (LN2_HI, LN2_LO)
    vbroadcastsd ymm15, [rip + .Lln2_hi]
    vmulpd       ymm0, ymm6, ymm15              # z_hi
    vmovapd      ymm1, ymm6
    vfmsub213pd  ymm1, ymm15, ymm0              # fma(f_hi, LN2_HI, -z_hi)
    vfmadd231pd  ymm1, ymm6, [rip + .Lln2_lo_v] # + f_hi * LN2_LO
    vfmadd231pd  ymm1, ymm7, ymm15              # + f_lo * LN2_HI (= z_lo)

    # 2-way Horner degree 14 for exp(z) in z2 = z_hi^2.
    vmulpd       ymm3, ymm0, ymm0               # z2
    vbroadcastsd ymm6, [rip + .Lec14]
    vbroadcastsd ymm7, [rip + .Lec13]
    vfmadd213pd  ymm6, ymm3, [rip + .Lec12_v]
    vfmadd213pd  ymm7, ymm3, [rip + .Lec11_v]
    vfmadd213pd  ymm6, ymm3, [rip + .Lec10_v]
    vfmadd213pd  ymm7, ymm3, [rip + .Lec9_v]
    vfmadd213pd  ymm6, ymm3, [rip + .Lec8_v]
    vfmadd213pd  ymm7, ymm3, [rip + .Lec7_v]
    vfmadd213pd  ymm6, ymm3, [rip + .Lec6_v]
    vfmadd213pd  ymm7, ymm3, [rip + .Lec5_v]
    vfmadd213pd  ymm6, ymm3, [rip + .Lec4_v]
    vfmadd213pd  ymm7, ymm3, [rip + .Lec3_v]
    vfmadd213pd  ymm6, ymm3, [rip + .Lec2_v]
    vfmadd231pd  ymm6, ymm7, ymm0               # ep = even + z_hi * odd

    # FastTwoSum(1.0, z_hi) + z_lo + z2 * ep
    vbroadcastsd ymm15, [rip + .Lone]
    vaddpd       ymm4, ymm15, ymm0              # sh
    vsubpd       ymm5, ymm15, ymm4              # 1 - sh
    vaddpd       ymm0, ymm5, ymm0               # sl
    vaddpd       ymm0, ymm0, ymm1               # + z_lo
    vfmadd231pd  ymm0, ymm3, ymm6               # + z2 * ep
    vaddpd       ymm0, ymm4, ymm0               # poly
    vmulpd       ymm0, ymm0, ymm2               # out = poly * scale

    vmovupd [rdx], ymm0
    add     rdi, 32
    add     rsi, 32
    add     rdx, 32
    sub     rcx, 4
    cmp     rcx, 4
    jae     .Lvec4
    jmp     .Ltail

.Lvec4_slow:
    mov     dword ptr [rsp - 8], 4
.Lvec4_slow_loop:
    vmovsd  xmm0, [rdi]
    vmovsd  xmm1, [rsi]
    lea     r10, [rip + .Lvec4_slow_ret]
    jmp     .Lscalar
.Lvec4_slow_ret:
    vmovsd  [rdx], xmm0
    add     rdi, 8
    add     rsi, 8
    add     rdx, 8
    dec     dword ptr [rsp - 8]
    jnz     .Lvec4_slow_loop
    sub     rcx, 4
    cmp     rcx, 4
    jae     .Lvec4

# ---------------------------------------------------------------------------
# Scalar tail: 0..3 elements remaining.
# ---------------------------------------------------------------------------
.Ltail:
    test    rcx, rcx
    jz      .Ldone
.Ltail_loop:
    vmovsd  xmm0, [rdi]
    vmovsd  xmm1, [rsi]
    lea     r10, [rip + .Ltail_ret]
    jmp     .Lscalar
.Ltail_ret:
    vmovsd  [rdx], xmm0
    add     rdi, 8
    add     rsi, 8
    add     rdx, 8
    dec     rcx
    jnz     .Ltail_loop

.Ldone:
    vzeroupper
    ret

# ---------------------------------------------------------------------------
# Scalar fallback: xmm0 = x, xmm1 = y -> xmm0 = x ** y, returns via r10.
# Matches Linux glibc sNaN semantics: sNaN in either operand returns qNaN +
# FE_INVALID BEFORE y == +/-0 or x == +1 checks.
# Preserves rdi, rsi, rdx, rcx, r8, r9, r11, [rsp - 8].
# ---------------------------------------------------------------------------
.Lscalar:
    vmovq   rax, xmm0
    mov     [rsp - 16], rax                 # xb
    vmovq   rax, xmm1
    mov     [rsp - 24], rax                 # yb

    # 1. Check sNaN in x or y FIRST (glibc rule: pow(sNaN, 0) / pow(1, sNaN) -> qNaN + FE_INVALID).
    mov     rax, [rsp - 16]
    mov     [rsp - 40], r8
    mov     [rsp - 48], r9
    mov     r8, 0x7fffffffffffffff
    and     rax, r8                         # ax
    mov     r9, 0x7ff0000000000000
    cmp     rax, r9
    jbe     .Lsc_chk_ysnan
    # x is NaN: check quiet bit (bit 51 = 0x0008000000000000).
    mov     r9, 0x0008000000000000
    test    rax, r9
    jz      .Lsc_snan
.Lsc_chk_ysnan:
    mov     rax, [rsp - 24]
    and     rax, r8                         # ay
    mov     r9, 0x7ff0000000000000
    cmp     rax, r9
    jbe     .Lsc_no_snan
    mov     r9, 0x0008000000000000
    test    rax, r9
    jz      .Lsc_snan
.Lsc_no_snan:
    # 2. y == +/-0.0 -> +1.0 (no flag, covers qNaN**0).
    test    rax, rax
    jz      .Lsc_one_pos
    # 3. x == +1.0 -> +1.0 (no flag, covers 1**qNaN).
    mov     rax, [rsp - 16]
    mov     r9, 0x3ff0000000000000
    cmp     rax, r9
    je      .Lsc_one_pos
    # 4. qNaN check.
    and     rax, r8                         # ax
    mov     r9, 0x7ff0000000000000
    cmp     rax, r9
    ja      .Lsc_nan
    mov     rax, [rsp - 24]
    and     rax, r8                         # ay
    cmp     rax, r9
    ja      .Lsc_nan
    # 5. |y| == inf.
    je      .Lsc_y_inf
    # 6. |x| == 0.
    mov     rax, [rsp - 16]
    and     rax, r8
    jz      .Lsc_x_zero
    # 7. |x| == inf.
    cmp     rax, r9
    je      .Lsc_x_inf

    # 8. Negative finite x.
    mov     qword ptr [rsp - 32], 0         # sign_out = 0
    mov     rax, [rsp - 16]
    test    rax, rax
    jns     .Lsc_x_pos
    vroundsd xmm2, xmm1, xmm1, 11           # trunc(y), no precision exc
    vucomisd xmm1, xmm2
    jne     .Lsc_invalid
    mov     rax, [rsp - 24]
    and     rax, r8                         # ay
    mov     r9, 0x4340000000000000          # 2^53
    cmp     rax, r9
    jae     .Lsc_neg_even
    vcvttsd2si rax, xmm1
    test    al, 1
    jz      .Lsc_neg_even
    mov     rax, 0x8000000000000000
    mov     [rsp - 32], rax
.Lsc_neg_even:
    mov     rax, [rsp - 16]
    and     rax, r8
    mov     [rsp - 16], rax                 # x = |x|
    vmovq   xmm0, rax
    mov     r9, 0x3ff0000000000000
    cmp     rax, r9
    je      .Lsc_one_signed

.Lsc_x_pos:
    # 9. Huge |y| >= 2^64 BEFORE y * L_hi!
    mov     rax, [rsp - 24]
    and     rax, r8                         # ay
    mov     r9, 0x43f0000000000000          # 2^64
    cmp     rax, r9
    jae     .Lsc_huge_y

    # Subnormal normalize x.
    mov     rax, [rsp - 16]                 # x > 0
    xor     r9d, r9d                        # e_adj = 0
    mov     [rsp - 56], r9
    mov     r9, 0x0010000000000000
    cmp     rax, r9
    jae     .Lsc_x_normal
    vmulsd  xmm0, xmm0, [rip + .Ltwo54]
    vmovq   rax, xmm0
    mov     qword ptr [rsp - 56], -54

.Lsc_x_normal:
    mov     r9, rax
    shr     r9, 52
    sub     r9, 1023
    add     r9, [rsp - 56]                  # e (int64)
    mov     r8, 0x000fffffffffffff
    and     rax, r8                         # frac
    mov     r8, 0x3ff0000000000000
    or      rax, r8                         # mb
    mov     [rsp - 56], rax                 # save mb
    mov     rax, [rsp - 56]
    mov     r8, 0x000fffffffffffff
    and     rax, r8
    mov     r8, 0x0000100000000000          # 1 << 44
    add     rax, r8
    shr     rax, 45                         # idx in [0, 128]
    cmp     rax, 128
    jne     .Lsc_nowrap
    xor     eax, eax
    inc     r9
    mov     r8, 0x0010000000000000
    sub     qword ptr [rsp - 56], r8
.Lsc_nowrap:
    vcvtsi2sd xmm7, xmm7, r9                # e (double)
    vmovq   xmm2, qword ptr [rsp - 56]      # m
    mov     r8, rax
    shl     r8, 45
    mov     r9, 0x3ff0000000000000
    or      r8, r9
    vmovq   xmm3, r8                        # c

    lea     r8, [rip + .Ltbl_inv_c]
    vmovsd  xmm4, [r8 + rax * 8]            # inv_c
    lea     r8, [rip + .Ltbl_log_hi]
    vmovsd  xmm5, [r8 + rax * 8]            # log_hi
    lea     r8, [rip + .Ltbl_log_lo]
    vmovsd  xmm6, [r8 + rax * 8]            # log_lo

    # u = m - c; r_hi = u * inv_c; r_lo = fma(-r_hi, c, u) * inv_c
    vsubsd       xmm2, xmm2, xmm3
    vmulsd       xmm8, xmm2, xmm4           # r_hi
    vfnmadd231sd xmm2, xmm8, xmm3
    vmulsd       xmm9, xmm2, xmm4           # r_lo

    # Horner c9..c3
    vmovsd      xmm10, [rip + .Llc9]
    vfmadd213sd xmm10, xmm8, [rip + .Llc8]
    vfmadd213sd xmm10, xmm8, [rip + .Llc7]
    vfmadd213sd xmm10, xmm8, [rip + .Llc6]
    vfmadd213sd xmm10, xmm8, [rip + .Llc5]
    vfmadd213sd xmm10, xmm8, [rip + .Llc4]
    vfmadd213sd xmm10, xmm8, [rip + .Llc3]  # p

    # t1 = r * C1
    vmovsd      xmm11, [rip + .Lc1_hi]
    vmulsd      xmm2, xmm8, xmm11           # t1h
    vmovsd      xmm3, xmm8, xmm8
    vfmsub213sd xmm3, xmm11, xmm2
    vfmadd231sd xmm3, xmm8, [rip + .Lc1_lo]
    vfmadd231sd xmm3, xmm9, xmm11           # t1l

    # t2 = r^2 * (C2 + r*p)
    vmulsd      xmm11, xmm8, xmm8           # r2
    vmovsd      xmm12, [rip + .Lc2_hi]
    vmulsd      xmm13, xmm11, xmm12         # t2h
    vmovsd      xmm14, xmm11, xmm11
    vfmsub213sd xmm14, xmm12, xmm13
    vfmadd231sd xmm14, xmm11, [rip + .Lc2_lo]
    vmulsd      xmm11, xmm11, xmm8          # r3
    vfmadd231sd xmm14, xmm11, xmm10         # t2l

    # TwoSum(t1h, t2h) + (t1l + t2l) -> (s_hi, s_lo)
    vaddsd  xmm10, xmm2, xmm13              # sh
    vsubsd  xmm11, xmm10, xmm2              # v
    vsubsd  xmm12, xmm10, xmm11
    vsubsd  xmm2, xmm2, xmm12
    vsubsd  xmm13, xmm13, xmm11
    vaddsd  xmm2, xmm2, xmm13
    vaddsd  xmm3, xmm3, xmm14
    vaddsd  xmm3, xmm2, xmm3
    vaddsd  xmm8, xmm10, xmm3               # s_hi
    vsubsd  xmm10, xmm10, xmm8
    vaddsd  xmm9, xmm10, xmm3               # s_lo

    # B_hi = e + log_hi; TwoSum(b_hi, s_hi) + (log_lo + s_lo) -> (L_hi, L_lo)
    vaddsd  xmm7, xmm7, xmm5
    vaddsd  xmm10, xmm7, xmm8               # sh
    vsubsd  xmm11, xmm10, xmm7              # v
    vsubsd  xmm12, xmm10, xmm11
    vsubsd  xmm7, xmm7, xmm12
    vsubsd  xmm8, xmm8, xmm11
    vaddsd  xmm7, xmm7, xmm8
    vaddsd  xmm6, xmm6, xmm9
    vaddsd  xmm6, xmm7, xmm6
    vaddsd  xmm2, xmm10, xmm6               # L_hi
    vsubsd  xmm10, xmm10, xmm2
    vaddsd  xmm3, xmm10, xmm6               # L_lo

    # TwoProd: p_hi = y * L_hi
    vmulsd   xmm4, xmm1, xmm2
    vucomisd xmm4, [rip + .Lover_lim]
    ja       .Lsc_overflow
    vucomisd xmm4, [rip + .Lunder_lim]
    jb       .Lsc_underflow

    vmovsd      xmm5, xmm1, xmm1
    vfmsub213sd xmm5, xmm2, xmm4
    vfmadd231sd xmm5, xmm1, xmm3            # p_lo

    # Reduce t = p_hi + p_lo = k + f_hi + f_lo via TwoSum
    vroundsd   xmm2, xmm4, xmm4, 8          # k (double)
    vcvttsd2si rax, xmm2                    # k (int64)
    vsubsd     xmm4, xmm4, xmm2             # f0
    vaddsd     xmm6, xmm4, xmm5             # f_hi
    vsubsd     xmm7, xmm6, xmm4
    vsubsd     xmm8, xmm6, xmm7
    vsubsd     xmm4, xmm4, xmm8
    vsubsd     xmm5, xmm5, xmm7
    vaddsd     xmm7, xmm4, xmm5             # f_lo

    # z = (f_hi, f_lo) * (LN2_HI, LN2_LO)
    vmovsd      xmm10, [rip + .Lln2_hi]
    vmulsd      xmm0, xmm6, xmm10           # z_hi
    vmovsd      xmm1, xmm6, xmm6
    vfmsub213sd xmm1, xmm10, xmm0
    vfmadd231sd xmm1, xmm6, [rip + .Lln2_lo]
    vfmadd231sd xmm1, xmm7, xmm10           # z_lo

    # Horner degree 14
    vmovsd      xmm3, [rip + .Lec14]
    vfmadd213sd xmm3, xmm0, [rip + .Lec13]
    vfmadd213sd xmm3, xmm0, [rip + .Lec12]
    vfmadd213sd xmm3, xmm0, [rip + .Lec11]
    vfmadd213sd xmm3, xmm0, [rip + .Lec10]
    vfmadd213sd xmm3, xmm0, [rip + .Lec9]
    vfmadd213sd xmm3, xmm0, [rip + .Lec8]
    vfmadd213sd xmm3, xmm0, [rip + .Lec7]
    vfmadd213sd xmm3, xmm0, [rip + .Lec6]
    vfmadd213sd xmm3, xmm0, [rip + .Lec5]
    vfmadd213sd xmm3, xmm0, [rip + .Lec4]
    vfmadd213sd xmm3, xmm0, [rip + .Lec3]
    vfmadd213sd xmm3, xmm0, [rip + .Lec2]

    vmulsd      xmm2, xmm0, xmm0            # z2
    vmovsd      xmm4, [rip + .Lone]
    vaddsd      xmm5, xmm4, xmm0            # sh
    vsubsd      xmm4, xmm4, xmm5            # 1 - sh
    vaddsd      xmm0, xmm4, xmm0            # sl
    vaddsd      xmm0, xmm0, xmm1            # + z_lo
    vfmadd231sd xmm0, xmm2, xmm3            # + z2 * ep
    vaddsd      xmm0, xmm5, xmm0            # poly

    cmp     rax, -1021
    jl      .Lsc_split_scale
    cmp     rax, 1023
    jg      .Lsc_split_scale
    add     rax, 1023
    shl     rax, 52
    vmovq   xmm1, rax
    vmulsd  xmm0, xmm0, xmm1
    jmp     .Lsc_apply_sign

.Lsc_split_scale:
    mov     r8, rax
    sar     r8, 1
    sub     rax, r8
    add     r8, 1023
    add     rax, 1023
    shl     r8, 52
    shl     rax, 52
    vmovq   xmm1, r8
    vmovq   xmm2, rax
    vmulsd  xmm0, xmm0, xmm1
    vmulsd  xmm0, xmm0, xmm2
    jmp     .Lsc_apply_sign

.Lsc_huge_y:
    mov     rax, [rsp - 16]                 # x > 0
    mov     r9, 0x3ff0000000000000
    cmp     rax, r9
    seta    al                              # x > 1.0
    mov     r9, [rsp - 24]
    shr     r9, 63                          # y < 0
    xor     al, r9b
    jnz     .Lsc_overflow
    jmp     .Lsc_underflow

.Lsc_overflow:
    vmovsd  xmm0, [rip + .Ldbl_max]
    vmulsd  xmm0, xmm0, xmm0
    jmp     .Lsc_apply_sign

.Lsc_underflow:
    vmovsd  xmm0, [rip + .Ldbl_min]
    vmulsd  xmm0, xmm0, xmm0

.Lsc_apply_sign:
    cmp     qword ptr [rsp - 32], 0
    jns     .Lsc_ret
    vxorpd  xmm0, xmm0, [rip + .Lsign_mask]
.Lsc_ret:
    mov     r8, [rsp - 40]
    mov     r9, [rsp - 48]
    jmp     r10

.Lsc_snan:
    vaddsd  xmm0, xmm0, xmm1                # qNaN + FE_INVALID
    jmp     .Lsc_ret

.Lsc_nan:
    vaddsd  xmm0, xmm0, xmm1
    jmp     .Lsc_ret

.Lsc_one_pos:
    vmovsd  xmm0, [rip + .Lone]
    jmp     .Lsc_ret

.Lsc_one_signed:
    mov     rax, 0x3ff0000000000000
    or      rax, [rsp - 32]
    vmovq   xmm0, rax
    jmp     .Lsc_ret

.Lsc_invalid:
    vxorpd  xmm0, xmm0, xmm0
    vdivsd  xmm0, xmm0, xmm0                # qNaN + FE_INVALID
    jmp     .Lsc_ret

.Lsc_y_inf:
    mov     rax, [rsp - 16]
    and     rax, r8
    mov     r9, 0x3ff0000000000000
    cmp     rax, r9
    je      .Lsc_one_pos
    seta    al
    mov     r9, [rsp - 24]
    shr     r9, 63
    xor     al, r9b
    jz      .Lsc_ret_zero_pos
    mov     rax, 0x7ff0000000000000
    vmovq   xmm0, rax
    jmp     .Lsc_ret
.Lsc_ret_zero_pos:
    vxorpd  xmm0, xmm0, xmm0
    jmp     .Lsc_ret

.Lsc_x_zero:
    xor     eax, eax
    mov     [rsp - 32], rax
    mov     rax, [rsp - 16]
    test    rax, rax
    jns     .Lsc_x0_done
    vroundsd xmm2, xmm1, xmm1, 11
    vucomisd xmm1, xmm2
    jne     .Lsc_x0_done
    mov     rax, [rsp - 24]
    and     rax, r8
    mov     r9, 0x4340000000000000
    cmp     rax, r9
    jae     .Lsc_x0_done
    vcvttsd2si rax, xmm1
    test    al, 1
    jz      .Lsc_x0_done
    mov     rax, 0x8000000000000000
    mov     [rsp - 32], rax
.Lsc_x0_done:
    mov     rax, [rsp - 24]
    test    rax, rax
    js      .Lsc_x0_negy
    vmovq   xmm0, qword ptr [rsp - 32]      # +/-0.0
    jmp     .Lsc_ret
.Lsc_x0_negy:
    mov     rax, 0x3ff0000000000000
    or      rax, [rsp - 32]
    vmovq   xmm0, rax
    vxorpd  xmm1, xmm1, xmm1
    vdivsd  xmm0, xmm0, xmm1                # +/-inf + FE_DIVBYZERO
    jmp     .Lsc_ret

.Lsc_x_inf:
    xor     eax, eax
    mov     [rsp - 32], rax
    mov     rax, [rsp - 16]
    test    rax, rax
    jns     .Lsc_xi_done
    vroundsd xmm2, xmm1, xmm1, 11
    vucomisd xmm1, xmm2
    jne     .Lsc_xi_done
    mov     rax, [rsp - 24]
    and     rax, r8
    mov     r9, 0x4340000000000000
    cmp     rax, r9
    jae     .Lsc_xi_done
    vcvttsd2si rax, xmm1
    test    al, 1
    jz      .Lsc_xi_done
    mov     rax, 0x8000000000000000
    mov     [rsp - 32], rax
.Lsc_xi_done:
    mov     rax, [rsp - 24]
    test    rax, rax
    js      .Lsc_xi_negy
    mov     rax, 0x7ff0000000000000
    or      rax, [rsp - 32]
    vmovq   xmm0, rax                       # +/-inf
    jmp     .Lsc_ret
.Lsc_xi_negy:
    vmovq   xmm0, qword ptr [rsp - 32]      # +/-0.0
    jmp     .Lsc_ret

# ---------------------------------------------------------------------------
# Read-only constants and 128-entry log2 table (3 KB total).
# ---------------------------------------------------------------------------
.section .rodata
.p2align 5
.Lnorm_min_v:         .quad 0x0010000000000000, 0x0010000000000000, 0x0010000000000000, 0x0010000000000000
.Lnorm_max_v:         .quad 0x7fe0000000000000, 0x7fe0000000000000, 0x7fe0000000000000, 0x7fe0000000000000
.Lnorm_span_biased_v: .quad 0xffdfffffffffffff, 0xffdfffffffffffff, 0xffdfffffffffffff, 0xffdfffffffffffff
.Lsign_v:             .quad 0x8000000000000000, 0x8000000000000000, 0x8000000000000000, 0x8000000000000000
.Labs_v:              .quad 0x7fffffffffffffff, 0x7fffffffffffffff, 0x7fffffffffffffff, 0x7fffffffffffffff
.Ly_max_v:            .quad 0x41cfffffffffffff, 0x41cfffffffffffff, 0x41cfffffffffffff, 0x41cfffffffffffff
.Lbias_v:             .quad 1023, 1023, 1023, 1023
.Lmant_v:             .quad 0x000fffffffffffff, 0x000fffffffffffff, 0x000fffffffffffff, 0x000fffffffffffff
.Lone_bits_v:         .quad 0x3ff0000000000000, 0x3ff0000000000000, 0x3ff0000000000000, 0x3ff0000000000000
.Lhalf_bin_v:         .quad 0x0000100000000000, 0x0000100000000000, 0x0000100000000000, 0x0000100000000000
.L128_v:              .quad 128, 128, 128, 128
.Lexp_step_v:         .quad 0x0010000000000000, 0x0010000000000000, 0x0010000000000000, 0x0010000000000000
.Lcvte_magic_v:       .quad 0x4338000000000000, 0x4338000000000000, 0x4338000000000000, 0x4338000000000000
.Lcvte_bias_v:        .quad 0x4338000000000000, 0x4338000000000000, 0x4338000000000000, 0x4338000000000000
.Lp_max_v:            .quad 0x408fe00000000000, 0x408fe00000000000, 0x408fe00000000000, 0x408fe00000000000
.Llc3_v:              .quad 0x3fdec709dc3a03fd, 0x3fdec709dc3a03fd, 0x3fdec709dc3a03fd, 0x3fdec709dc3a03fd
.Llc4_v:              .quad 0xbfd71547652b82fe, 0xbfd71547652b82fe, 0xbfd71547652b82fe, 0xbfd71547652b82fe
.Llc5_v:              .quad 0x3fd2776c50ef9bfe, 0x3fd2776c50ef9bfe, 0x3fd2776c50ef9bfe, 0x3fd2776c50ef9bfe
.Llc6_v:              .quad 0xbfcec709dc3a03fd, 0xbfcec709dc3a03fd, 0xbfcec709dc3a03fd, 0xbfcec709dc3a03fd
.Llc7_v:              .quad 0x3fca61762a7aded9, 0x3fca61762a7aded9, 0x3fca61762a7aded9, 0x3fca61762a7aded9
.Llc8_v:              .quad 0xbfc71547652b82fe, 0xbfc71547652b82fe, 0xbfc71547652b82fe, 0xbfc71547652b82fe
.Lc1_lo_v:            .quad 0x3c7777d0ffda0d24, 0x3c7777d0ffda0d24, 0x3c7777d0ffda0d24, 0x3c7777d0ffda0d24
.Lc2_lo_v:            .quad 0xbc6777d0ffda0d24, 0xbc6777d0ffda0d24, 0xbc6777d0ffda0d24, 0xbc6777d0ffda0d24
.Lln2_lo_v:           .quad 0x3c7abc9e3b39803f, 0x3c7abc9e3b39803f, 0x3c7abc9e3b39803f, 0x3c7abc9e3b39803f
.Lec2_v:              .quad 0x3fe0000000000000, 0x3fe0000000000000, 0x3fe0000000000000, 0x3fe0000000000000
.Lec3_v:              .quad 0x3fc5555555555555, 0x3fc5555555555555, 0x3fc5555555555555, 0x3fc5555555555555
.Lec4_v:              .quad 0x3fa5555555555555, 0x3fa5555555555555, 0x3fa5555555555555, 0x3fa5555555555555
.Lec5_v:              .quad 0x3f81111111111111, 0x3f81111111111111, 0x3f81111111111111, 0x3f81111111111111
.Lec6_v:              .quad 0x3f56c16c16c16c17, 0x3f56c16c16c16c17, 0x3f56c16c16c16c17, 0x3f56c16c16c16c17
.Lec7_v:              .quad 0x3f2a01a01a01a01a, 0x3f2a01a01a01a01a, 0x3f2a01a01a01a01a, 0x3f2a01a01a01a01a
.Lec8_v:              .quad 0x3efa01a01a01a01a, 0x3efa01a01a01a01a, 0x3efa01a01a01a01a, 0x3efa01a01a01a01a
.Lec9_v:              .quad 0x3ec71de3a556c734, 0x3ec71de3a556c734, 0x3ec71de3a556c734, 0x3ec71de3a556c734
.Lec10_v:             .quad 0x3e927e4fb7789f5c, 0x3e927e4fb7789f5c, 0x3e927e4fb7789f5c, 0x3e927e4fb7789f5c
.Lec11_v:             .quad 0x3e5ae64567f544e4, 0x3e5ae64567f544e4, 0x3e5ae64567f544e4, 0x3e5ae64567f544e4
.Lec12_v:             .quad 0x3e21eed8eff8d898, 0x3e21eed8eff8d898, 0x3e21eed8eff8d898, 0x3e21eed8eff8d898

.p2align 3
.Lsign_mask:   .quad 0x8000000000000000
.Lone:         .quad 0x3ff0000000000000
.Ltwo54:       .quad 0x4350000000000000
.Lmagic_bias:  .quad 0x43380000000003ff
.Lover_lim:    .quad 0x4090020000000000
.Lunder_lim:   .quad 0xc090ce0000000000
.Ldbl_max:     .quad 0x7fefffffffffffff
.Ldbl_min:     .quad 0x0010000000000000
.Lc1_hi:       .quad 0x3ff71547652b82fe
.Lc1_lo:       .quad 0x3c7777d0ffda0d24
.Lc2_hi:       .quad 0xbfe71547652b82fe
.Lc2_lo:       .quad 0xbc6777d0ffda0d24
.Llc3:         .quad 0x3fdec709dc3a03fd
.Llc4:         .quad 0xbfd71547652b82fe
.Llc5:         .quad 0x3fd2776c50ef9bfe
.Llc6:         .quad 0xbfcec709dc3a03fd
.Llc7:         .quad 0x3fca61762a7aded9
.Llc8:         .quad 0xbfc71547652b82fe
.Llc9:         .quad 0x3fc484b13d7c02a9
.Lln2_hi:      .quad 0x3fe62e42fefa39ef
.Lln2_lo:      .quad 0x3c7abc9e3b39803f
.Lec2:         .quad 0x3fe0000000000000
.Lec3:         .quad 0x3fc5555555555555
.Lec4:         .quad 0x3fa5555555555555
.Lec5:         .quad 0x3f81111111111111
.Lec6:         .quad 0x3f56c16c16c16c17
.Lec7:         .quad 0x3f2a01a01a01a01a
.Lec8:         .quad 0x3efa01a01a01a01a
.Lec9:         .quad 0x3ec71de3a556c734
.Lec10:        .quad 0x3e927e4fb7789f5c
.Lec11:        .quad 0x3e5ae64567f544e4
.Lec12:        .quad 0x3e21eed8eff8d898
.Lec13:        .quad 0x3de6124613a86d09
.Lec14:        .quad 0x3da93974a8c07c9d

.p2align 5
.Ltbl_inv_c:
    .quad 0x3ff0000000000000, 0x3fefc07f01fc07f0, 0x3fef81f81f81f820, 0x3fef44659e4a4271
    .quad 0x3fef07c1f07c1f08, 0x3feecc07b301ecc0, 0x3fee9131abf0b767, 0x3fee573ac901e574
    .quad 0x3fee1e1e1e1e1e1e, 0x3fede5d6e3f8868a, 0x3fedae6076b981db, 0x3fed77b654b82c34
    .quad 0x3fed41d41d41d41d, 0x3fed0cb58f6ec074, 0x3fecd85689039b0b, 0x3feca4b3055ee191
    .quad 0x3fec71c71c71c71c, 0x3fec3f8f01c3f8f0, 0x3fec0e070381c0e0, 0x3febdd2b899406f7
    .quad 0x3febacf914c1bad0, 0x3feb7d6c3dda338b, 0x3feb4e81b4e81b4f, 0x3feb2036406c80d9
    .quad 0x3feaf286bca1af28, 0x3feac5701ac5701b, 0x3fea98ef606a63be, 0x3fea6d01a6d01a6d
    .quad 0x3fea41a41a41a41a, 0x3fea16d3f97a4b02, 0x3fe9ec8e951033d9, 0x3fe9c2d14ee4a102
    .quad 0x3fe999999999999a, 0x3fe970e4f80cb872, 0x3fe948b0fcd6e9e0, 0x3fe920fb49d0e229
    .quad 0x3fe8f9c18f9c18fa, 0x3fe8d3018d3018d3, 0x3fe8acb90f6bf3aa, 0x3fe886e5f0abb04a
    .quad 0x3fe8618618618618, 0x3fe83c977ab2bedd, 0x3fe8181818181818, 0x3fe7f405fd017f40
    .quad 0x3fe7d05f417d05f4, 0x3fe7ad2208e0ecc3, 0x3fe78a4c8178a4c8, 0x3fe767dce434a9b1
    .quad 0x3fe745d1745d1746, 0x3fe724287f46debc, 0x3fe702e05c0b8170, 0x3fe6e1f76b4337c7
    .quad 0x3fe6c16c16c16c17, 0x3fe6a13cd1537290, 0x3fe6816816816817, 0x3fe661ec6a5122f9
    .quad 0x3fe642c8590b2164, 0x3fe623fa77016240, 0x3fe6058160581606, 0x3fe5e75bb8d015e7
    .quad 0x3fe5c9882b931057, 0x3fe5ac056b015ac0, 0x3fe58ed2308158ed, 0x3fe571ed3c506b3a
    .quad 0x3fe5555555555555, 0x3fe5390948f40feb, 0x3fe51d07eae2f815, 0x3fe5015015015015
    .quad 0x3fe4e5e0a72f0539, 0x3fe4cab88725af6e, 0x3fe4afd6a052bf5b, 0x3fe49539e3b2d067
    .quad 0x3fe47ae147ae147b, 0x3fe460cbc7f5cf9a, 0x3fe446f86562d9fb, 0x3fe42d6625d51f87
    .quad 0x3fe4141414141414, 0x3fe3fb013fb013fb, 0x3fe3e22cbce4a902, 0x3fe3c995a47babe7
    .quad 0x3fe3b13b13b13b14, 0x3fe3991c2c187f63, 0x3fe3813813813814, 0x3fe3698df3de0748
    .quad 0x3fe3521cfb2b78c1, 0x3fe33ae45b57bcb2, 0x3fe323e34a2b10bf, 0x3fe30d190130d190
    .quad 0x3fe2f684bda12f68, 0x3fe2e025c04b8097, 0x3fe2c9fb4d812ca0, 0x3fe2b404ad012b40
    .quad 0x3fe29e4129e4129e, 0x3fe288b01288b013, 0x3fe27350b8812735, 0x3fe25e22708092f1
    .quad 0x3fe2492492492492, 0x3fe23456789abcdf, 0x3fe21fb78121fb78, 0x3fe20b470c67c0d9
    .quad 0x3fe1f7047dc11f70, 0x3fe1e2ef3b3fb874, 0x3fe1cf06ada2811d, 0x3fe1bb4a4046ed29
    .quad 0x3fe1a7b9611a7b96, 0x3fe19453808ca29c, 0x3fe1811811811812, 0x3fe16e0689427379
    .quad 0x3fe15b1e5f75270d, 0x3fe1485f0e0acd3b, 0x3fe135c81135c811, 0x3fe12358e75d3033
    .quad 0x3fe1111111111111, 0x3fe0fef010fef011, 0x3fe0ecf56be69c90, 0x3fe0db20a88f4696
    .quad 0x3fe0c9714fbcda3b, 0x3fe0b7e6ec259dc8, 0x3fe0a6810a6810a7, 0x3fe0953f39010954
    .quad 0x3fe0842108421084, 0x3fe073260a47f7c6, 0x3fe0624dd2f1a9fc, 0x3fe05197f7d73404
    .quad 0x3fe0410410410410, 0x3fe03091b51f5e1a, 0x3fe0204081020408, 0x3fe0101010101010

.p2align 5
.Ltbl_log_hi:
    .quad 0x0000000000000000, 0x3f86fe50b6f00000, 0x3f96e79685c20000, 0x3fa11cd1d5130000
    .quad 0x3fa6bad3758f0000, 0x3fac4dfab90b0000, 0x3fb0eb389fa28000, 0x3fb3aa2fdd280000
    .quad 0x3fb663f6fac90000, 0x3fb918a16e460000, 0x3fbbc84240ad8000, 0x3fbe72ec117f8000
    .quad 0x3fc08c588cda8000, 0x3fc1dcd197554000, 0x3fc32ae9e278c000, 0x3fc476a9f9840000
    .quad 0x3fc5c01a39fbc000, 0x3fc70742d4ef0000, 0x3fc84c2bd02f0000, 0x3fc98edd077e8000
    .quad 0x3fcacf5e2db50000, 0x3fcc0db6cdd94000, 0x3fcd49ee4c324000, 0x3fce840be74e8000
    .quad 0x3fcfbc16b9028000, 0x3fd0790adbb04000, 0x3fd11307dad30000, 0x3fd1ac05b2920000
    .quad 0x3fd24407ab0e0000, 0x3fd2db10fc4da000, 0x3fd37124cea4c000, 0x3fd406463b1b0000
    .quad 0x3fd49a784bcd2000, 0x3fd52dbdfc4ca000, 0x3fd5c01a39fbe000, 0x3fd6518fe4678000
    .quad 0x3fd6e221cd9d0000, 0x3fd771d2ba7f0000, 0x3fd800a563162000, 0x3fd88e9c72e0c000
    .quad 0x3fd91bba891f2000, 0x3fd9a802391e2000, 0x3fda33760a7f6000, 0x3fdabe18797f2000
    .quad 0x3fdb47ebf7388000, 0x3fdbd0f2e9e7a000, 0x3fdc592fad296000, 0x3fdce0a4923a6000
    .quad 0x3fdd6753e032e000, 0x3fdded3fd4424000, 0x3fde726aa1e76000, 0x3fdef6d67328e000
    .quad 0x3fdf7a8568cb0000, 0x3fdffd799a840000, 0x3fe03fda8b97a000, 0x3fe0809cf27f7000
    .quad 0x3fe0c10500d64000, 0x3fe10113b153d000, 0x3fe140c9faa1e000, 0x3fe18028cf729000
    .quad 0x3fe1bf311e95d000, 0x3fe1fde3d30e8000, 0x3fe23c41d4272000, 0x3fe27a4c0585d000
    .quad 0x3fe2b803473f8000, 0x3fe2f56875eb4000, 0x3fe3327c6ab4a000, 0x3fe36f3ffb6d9000
    .quad 0x3fe3abb3faa02000, 0x3fe3e7d9379f7000, 0x3fe423b07e987000, 0x3fe45f3a98a20000
    .quad 0x3fe49a784bcd2000, 0x3fe4d56a5b33d000, 0x3fe510118708b000, 0x3fe54a6e8ca54000
    .quad 0x3fe584822698a000, 0x3fe5be4d0cb51000, 0x3fe5f7cff41e1000, 0x3fe6310b8f553000
    .quad 0x3fe66a008e479000, 0x3fe6a2af9e5a1000, 0x3fe6db196a762000, 0x3fe7133e9b157000
    .quad 0x3fe74b1fd64e0000, 0x3fe782bdbfdda000, 0x3fe7ba18f9350000, 0x3fe7f1322182d000
    .quad 0x3fe82809d5be7000, 0x3fe85ea0b0b28000, 0x3fe894f74b06f000, 0x3fe8cb0e3b4b4000
    .quad 0x3fe900e616000000, 0x3fe9367f6da0b000, 0x3fe96bdad2acb000, 0x3fe9a0f8d3b0e000
    .quad 0x3fe9d5d9fd501000, 0x3fea0a7eda4c1000, 0x3fea3ee7f38e2000, 0x3fea7315d02f2000
    .quad 0x3feaa708f5801000, 0x3feadac1e711d000, 0x3feb0e4126bcd000, 0x3feb418734a90000
    .quad 0x3feb74948f553000, 0x3feba769b39e5000, 0x3febda071cc68000, 0x3fec0c6d447c6000
    .quad 0x3fec3e9ca2e1a000, 0x3fec7095ae91e000, 0x3feca258dca93000, 0x3fecd3e6a0ca9000
    .quad 0x3fed053f6d261000, 0x3fed3663b27f3000, 0x3fed6753e032f000, 0x3fed9810643d6000
    .quad 0x3fedc899ab3ff000, 0x3fedf8f02086b000, 0x3fee29142e0e0000, 0x3fee59063c882000
    .quad 0x3fee88c6b3627000, 0x3feeb855f8ca9000, 0x3feee7b471b3b000, 0x3fef16e281db7000
    .quad 0x3fef45e08bcf0000, 0x3fef74aef0efb000, 0x3fefa34e1177c000, 0x3fefd1be4c7f3000

.p2align 5
.Ltbl_log_lo:
    .quad 0x0000000000000000, 0xbd3ef5d00e390a00, 0x3d4a45314dc4fc42, 0x3d3a0976c0a2827d
    .quad 0xbcf3c6764fc87b4a, 0xbd452842c1c1e586, 0x3d3f9ab3cf74baba, 0xbd2c7a4ff65ddbc9
    .quad 0x3d33167ccc538261, 0x3d49ad57391924a7, 0x3d45dd31d962d373, 0x3d42d90e5edaecee
    .quad 0xbd2871a7610e40bd, 0xbd4484a15babcf88, 0xbd41e5e0ae0d3f8a, 0xbd31659d8e2d7d38
    .quad 0x3d46879fa00b120a, 0x3d13f94e00e7d6bc, 0x3d1d97ee9124773b, 0xbd3e41fa0a62e6ae
    .quad 0xbd436c101ee13440, 0x3d3bdc81c4db3134, 0x3d496fc8f4b56502, 0xbd45b338360c2ae2
    .quad 0xbd47f5dc57266758, 0xbd4fed21f9cb2cc5, 0x3d46eb9612e0b4f3, 0xbd4f1f5ae718f241
    .quad 0x3d3ce60916e52e91, 0xbd354243b21709ce, 0x3d4bd9b32266d92c, 0x3d3125d6cbcd1095
    .quad 0xbd31d406db502403, 0xbd429904613e33c0, 0xbd42f0c0bfe9dbec, 0xbd31646b761c48de
    .quad 0x3d49bcaf1aa4168a, 0xbd33106e404cabb7, 0xbd2d5e6a8a4fb059, 0xbd4bb4b69336b66e
    .quad 0xbd41ee969a95f529, 0x3d2979a5db68721d, 0x3cf4275f1035e5e8, 0xbd06e3cb71b554e7
    .quad 0x3d250520a377c7ec, 0xbd4f9ea977a639c0, 0xbd32a606046ad444, 0xbd3e0cda8bd74461
    .quad 0x3d441dfc7d7c3321, 0xbd43676289cd3dd4, 0xbd465be75cc3da17, 0x3d2103e8f00d41c8
    .quad 0x3d3b3b3864c60011, 0xbcf9518ce032f41d, 0xbd4a0331af2e6fea, 0x3cfea92d9e0e8ac2
    .quad 0xbd45669df6a2b592, 0xbd4c56138c894641, 0x3d450e785694a8c6, 0x3d4da93ae3a5f451
    .quad 0x3cdbc76a2753b99b, 0x3d22642415d47384, 0x3d4f20203b3186a6, 0xbd401fea1ec47c71
    .quad 0xbd44bc302ffa76fb, 0xbd1b3d7b0e65d2ce, 0xbd3ac9bca36fd02e, 0x3d262404772a151d
    .quad 0x3d266cccab240e90, 0x3ce66ae2a7ada553, 0xbd455a63e278bad5, 0x3d4ce2935fff809a
    .quad 0xbd41d406db502403, 0xbd23bb5921006679, 0xbd4c1c885adb21d3, 0x3d3c6d8d86531d56
    .quad 0xbd3661e393a16b95, 0x3d40d2abacfc0489, 0xbd49451cd394fe8d, 0x3d02101a9685c779
    .quad 0xbd4cd0cb4492f1bc, 0xbd1ebefecd51a1bf, 0xbd4ad89a083e072a, 0xbd3c20d74c0211bf
    .quad 0x3d4d4f1b95e0ff45, 0x3d495def21f8497b, 0x3d37204f55bbf90d, 0xbd1d45da26510033
    .quad 0x3d0cb6f70109b0f1, 0xbd4367bde40c5e6d, 0xbd0d2fe4574e09b9, 0xbd4109325dd5e814
    .quad 0x3d3667f21fa8423f, 0xbd43458cde69308c, 0x3d47d7bfb12454c5, 0x3d03f7a55cd2af4c
    .quad 0x3d166cccab240e90, 0x3d22ce6312ebb81d, 0xbd4f84be19cb9578, 0x3d18f7aac147fdc1
    .quad 0x3d434df378df21ad, 0xbd4f34baa74a7942, 0xbd4e50a1644ac794, 0x3d117b2f1731efbe
    .quad 0x3d36d25a5b8a19b2, 0xbd4a6fc41e0487ad, 0xbd2924ae921f7eca, 0xbd3164e932b2d51c
    .quad 0x3d054cda62d3926e, 0x3d2c760bc9b188c4, 0x3d38b1aff71c8605, 0xbd4be4f6f22dbbad
    .quad 0xbd4da6339da288fc, 0x3d2d5297837adb4b, 0xbd47c407050799bf, 0x3d48530f101bad19
    .quad 0x3d45b1799ceaeb51, 0xbd1a768216f872eb, 0x3d2401fbaaa67e3c, 0x3d3672b0c88d4dd6
    .quad 0xbd4635577970e040, 0xbd4c13cad28e6311, 0xbd4abe0a48f83604, 0x3d48c0ec864a3085
    .quad 0x3d495539356f93dc, 0xbd048a179268271d, 0x3d319b14945cf6ba, 0xbd441af53778c7cc

.section .note.GNU-stack,"",@progbits
