.intel_syntax noprefix
# void erfc_inexact_f64(const double *x, double *out, size_t n);
#
# rdi = x, rsi = out, rdx = n. out[i] = erfc(x[i]) within 4 ULP of exact (10 ULP
# against libm `math.erfc`) across the full IEEE-754 float64 domain (including
# accurate subnormals on [26.54, 27.285)).
#
# Fast paths for homogeneous 4-element vectors:
#   - |x| < 0.5:          FastTwoSum(1, -x*C0_HI) - fma(x, C0_LO, x^3*P8(x^2))
#   - 3.0 <= x < 26.54:   exp(-x^2) * P6(1/x^2) / (x * Q6(1/x^2))
#   - 0.5 <= |x| < 3.0:   exp(-x^2) * P7(|x|) / Q7(|x|) (mirrored for x < 0)
# Mixed/special vectors route through .Lscalar (integer NaN quieting, zero flags,
# and split-exponent 2^k1 * 2^k2 subnormal scaling on [26.54, 27.285)).

.text
.globl erfc_inexact_f64
.type erfc_inexact_f64, @function
.p2align 4
erfc_inexact_f64:
    vbroadcastsd ymm15, [rip + .Labs_mask]
    vbroadcastsd ymm14, [rip + .Lsign_bit]
    vbroadcastsd ymm13, [rip + .Lone]
    vbroadcastsd ymm12, [rip + .Ltwo]

    cmp     rdx, 4
    jb      .Ltail

.p2align 4
.Lvec4:
    vmovupd  ymm0, [rdi]                    # orig x
    vandpd   ymm2, ymm0, ymm15              # |x|

    # Fast path 1: all 4 lanes |x| < 0.5 (integer unsigned compare rejects NaN/inf).
    vbroadcastsd ymm4, [rip + .Lhalf]
    vpcmpgtq ymm5, ymm4, ymm2
    vmovmskpd eax, ymm5
    cmp      eax, 15
    je       .Lvec4_small

    # Fast path 2: all 4 lanes 3.0 <= x < 26.54 (positive; sign bit 0 -> unsigned).
    vpcmpgtq ymm5, ymm0, [rip + .Lthree_m1_v]
    vpcmpgtq ymm6, ymm0, [rip + .Ltail_max_m1_v]
    vandnpd  ymm5, ymm6, ymm5
    # Reject negative/NaN/inf via sign+exponent < 0x403a8a3d70a3d70a already covered by vpcmpgtq?
    # Wait: vpcmpgtq is SIGNED, so x < 0 is NOT > 3.0_m1, and NaN with sign 0 IS > tail_max_m1!
    # Therefore sign==0 && x > 3.0_m1 && x <= tail_max_m1 is exact for [3.0, 26.54)!
    vmovmskpd eax, ymm5
    cmp      eax, 15
    je       .Lvec4_tail_pos

    # Fast path 3: all 4 lanes 0.5 <= |x| < 3.0.
    vpcmpgtq ymm5, ymm2, [rip + .Lhalf_m1_v]
    vpcmpgtq ymm6, ymm2, [rip + .Lthree_m1_v]
    vandnpd  ymm5, ymm6, ymm5
    vmovmskpd eax, ymm5
    cmp      eax, 15
    je       .Lvec4_mid

    # Mixed/special quad -> scalar fallback for 4 elements.
    mov      r8d, 4
.Lvec4_slow_loop:
    vmovsd   xmm0, [rdi]
    lea      r10, [rip + .Lvec4_slow_ret]
    jmp      .Lscalar
.Lvec4_slow_ret:
    vmovsd   [rsi], xmm0
    add      rdi, 8
    add      rsi, 8
    dec      r8d
    jnz      .Lvec4_slow_loop
    sub      rdx, 4
    cmp      rdx, 4
    jae      .Lvec4
    jmp      .Ltail

.Lvec4_small:
    vmulpd       ymm4, ymm0, ymm0
    vbroadcastsd ymm8, [rip + .Ls8]
    vfmadd213pd  ymm8, ymm4, [rip + .Ls7_v]
    vfmadd213pd  ymm8, ymm4, [rip + .Ls6_v]
    vfmadd213pd  ymm8, ymm4, [rip + .Ls5_v]
    vfmadd213pd  ymm8, ymm4, [rip + .Ls4_v]
    vfmadd213pd  ymm8, ymm4, [rip + .Ls3_v]
    vfmadd213pd  ymm8, ymm4, [rip + .Ls2_v]
    vfmadd213pd  ymm8, ymm4, [rip + .Ls1_v]
    vfmadd213pd  ymm8, ymm4, [rip + .Ls0_v]
    vmulpd       ymm4, ymm0, ymm4           # x^3
    vmulpd       ymm2, ymm0, [rip + .Lc0_hi_v]
    vxorpd       ymm2, ymm2, ymm14          # a = -x*C0_HI
    vaddpd       ymm6, ymm13, ymm2          # sh = 1 + a
    vsubpd       ymm7, ymm13, ymm6          # 1 - sh
    vaddpd       ymm2, ymm7, ymm2           # sl
    vmulpd       ymm0, ymm0, [rip + .Lc0_lo_v]
    vfmadd231pd  ymm0, ymm4, ymm8           # fma(x, C0_LO, x^3*P(t))
    vsubpd       ymm2, ymm2, ymm0
    vaddpd       ymm0, ymm6, ymm2
    vmovupd  [rsi], ymm0
    add      rdi, 32
    add      rsi, 32
    sub      rdx, 4
    cmp      rdx, 4
    jae      .Lvec4
    jmp      .Ltail

.Lvec4_mid:
    vandpd       ymm1, ymm0, ymm14          # sign
    vbroadcastsd ymm8, [rip + .Lmp7]
    vbroadcastsd ymm9, [rip + .Lmq7]
    vfmadd213pd  ymm8, ymm2, [rip + .Lmp6_v]
    vfmadd213pd  ymm9, ymm2, [rip + .Lmq6_v]
    vfmadd213pd  ymm8, ymm2, [rip + .Lmp5_v]
    vfmadd213pd  ymm9, ymm2, [rip + .Lmq5_v]
    vfmadd213pd  ymm8, ymm2, [rip + .Lmp4_v]
    vfmadd213pd  ymm9, ymm2, [rip + .Lmq4_v]
    vfmadd213pd  ymm8, ymm2, [rip + .Lmp3_v]
    vfmadd213pd  ymm9, ymm2, [rip + .Lmq3_v]
    vfmadd213pd  ymm8, ymm2, [rip + .Lmp2_v]
    vfmadd213pd  ymm9, ymm2, [rip + .Lmq2_v]
    vfmadd213pd  ymm8, ymm2, [rip + .Lmp1_v]
    vfmadd213pd  ymm9, ymm2, [rip + .Lmq1_v]
    vfmadd213pd  ymm8, ymm2, [rip + .Lmp0_v]
    vfmadd213pd  ymm9, ymm2, ymm13
    vdivpd       ymm11, ymm8, ymm9          # erfcx(a)

    vmulpd       ymm8, ymm2, ymm2
    vxorpd       ymm9, ymm8, ymm14
    vfmadd231pd  ymm9, ymm2, ymm2           # s_lo
    vxorpd       ymm2, ymm8, ymm14          # z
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
    vbroadcastsd ymm7, [rip + .Le11]
    vfmadd213pd  ymm7, ymm9, [rip + .Le9_v]
    vfmadd213pd  ymm7, ymm9, [rip + .Le7_v]
    vfmadd213pd  ymm7, ymm9, [rip + .Le5_v]
    vfmadd213pd  ymm7, ymm9, [rip + .Le3_v]
    vfmadd231pd  ymm10, ymm7, ymm2
    vaddpd       ymm7, ymm13, ymm2
    vsubpd       ymm6, ymm13, ymm7
    vaddpd       ymm6, ymm6, ymm2
    vfmadd231pd  ymm6, ymm9, ymm10
    vaddpd       ymm7, ymm7, ymm6
    vmulpd       ymm7, ymm7, ymm8
    vmulpd       ymm7, ymm7, ymm11          # r = exp(-a^2)*erfcx(a)
    vsubpd       ymm8, ymm12, ymm7          # 2 - r
    vblendvpd    ymm7, ymm7, ymm8, ymm1
    vmovupd  [rsi], ymm7
    add      rdi, 32
    add      rsi, 32
    sub      rdx, 4
    cmp      rdx, 4
    jae      .Lvec4
    jmp      .Ltail

.Lvec4_tail_pos:
    vmulpd       ymm4, ymm0, ymm0           # s_hi = a*a
    vxorpd       ymm5, ymm4, ymm14
    vfmadd231pd  ymm5, ymm0, ymm0           # s_lo
    vdivpd       ymm2, ymm13, ymm4          # w = 1 / (a*a)
    vbroadcastsd ymm8, [rip + .Ltp6]
    vbroadcastsd ymm9, [rip + .Ltq6]
    vfmadd213pd  ymm8, ymm2, [rip + .Ltp5_v]
    vfmadd213pd  ymm9, ymm2, [rip + .Ltq5_v]
    vfmadd213pd  ymm8, ymm2, [rip + .Ltp4_v]
    vfmadd213pd  ymm9, ymm2, [rip + .Ltq4_v]
    vfmadd213pd  ymm8, ymm2, [rip + .Ltp3_v]
    vfmadd213pd  ymm9, ymm2, [rip + .Ltq3_v]
    vfmadd213pd  ymm8, ymm2, [rip + .Ltp2_v]
    vfmadd213pd  ymm9, ymm2, [rip + .Ltq2_v]
    vfmadd213pd  ymm8, ymm2, [rip + .Ltp1_v]
    vfmadd213pd  ymm9, ymm2, [rip + .Ltq1_v]
    vfmadd213pd  ymm8, ymm2, [rip + .Ltp0_v]
    vfmadd213pd  ymm9, ymm2, ymm13
    vmulpd       ymm9, ymm0, ymm9
    vdivpd       ymm11, ymm8, ymm9          # erfcx(a)

    vxorpd       ymm2, ymm4, ymm14          # z = -s_hi
    vbroadcastsd ymm10, [rip + .Lmagic_bias]
    vmovapd      ymm8, ymm10
    vfmadd231pd  ymm8, ymm2, [rip + .Linv_ln2_v]
    vsubpd       ymm10, ymm8, ymm10
    vpsllq       ymm8, ymm8, 52
    vfnmadd231pd ymm2, ymm10, [rip + .Lln2_hi_v]
    vfnmadd231pd ymm2, ymm10, [rip + .Lln2_lo_v]
    vsubpd       ymm2, ymm2, ymm5
    vmulpd       ymm9, ymm2, ymm2
    vbroadcastsd ymm10, [rip + .Le12]
    vfmadd213pd  ymm10, ymm9, [rip + .Le10_v]
    vfmadd213pd  ymm10, ymm9, [rip + .Le8_v]
    vfmadd213pd  ymm10, ymm9, [rip + .Le6_v]
    vfmadd213pd  ymm10, ymm9, [rip + .Le4_v]
    vfmadd213pd  ymm10, ymm9, [rip + .Le2_v]
    vbroadcastsd ymm7, [rip + .Le11]
    vfmadd213pd  ymm7, ymm9, [rip + .Le9_v]
    vfmadd213pd  ymm7, ymm9, [rip + .Le7_v]
    vfmadd213pd  ymm7, ymm9, [rip + .Le5_v]
    vfmadd213pd  ymm7, ymm9, [rip + .Le3_v]
    vfmadd231pd  ymm10, ymm7, ymm2
    vaddpd       ymm7, ymm13, ymm2
    vsubpd       ymm6, ymm13, ymm7
    vaddpd       ymm6, ymm6, ymm2
    vfmadd231pd  ymm6, ymm9, ymm10
    vaddpd       ymm7, ymm7, ymm6
    vmulpd       ymm7, ymm7, ymm8
    vmulpd       ymm7, ymm7, ymm11
    vmovupd  [rsi], ymm7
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
# Scalar fallback: xmm0 = x -> xmm0 = erfc(x), returns via r10.
# Preserves rdi, rsi, rdx, r8, ymm12..ymm15.
# ---------------------------------------------------------------------------
.Lscalar:
    vmovq   rax, xmm0
    mov     rcx, rax
    mov     r9, 0x7fffffffffffffff
    and     rcx, r9
    mov     r11, 0x7ff0000000000000
    cmp     rcx, r11
    ja      .Lsc_nan

    mov     r11, 0x3fe0000000000000     # 0.5
    cmp     rcx, r11
    jb      .Lsc_small

    test    rax, rax
    js      .Lsc_neg

    mov     r11, 0x403b48f5c28f5c29     # 27.285
    cmp     rcx, r11
    jae     .Lsc_zero

    vmovq   xmm2, rcx                   # a = x
    mov     r11, 0x4008000000000000     # 3.0
    cmp     rcx, r11
    jb      .Lsc_mid_pos

    # 3.0 <= x < 27.285: tail [6/6] with split-exponent scaling.
    vmulsd  xmm4, xmm2, xmm2
    vxorpd  xmm5, xmm4, xmm14
    vfmadd231sd xmm5, xmm2, xmm2        # s_lo
    vdivsd  xmm3, xmm13, xmm4           # w = 1 / (a*a)
    vmovsd  xmm8, [rip + .Ltp6]
    vmovsd  xmm9, [rip + .Ltq6]
    vfmadd213sd xmm8, xmm3, [rip + .Ltp5_v]
    vfmadd213sd xmm9, xmm3, [rip + .Ltq5_v]
    vfmadd213sd xmm8, xmm3, [rip + .Ltp4_v]
    vfmadd213sd xmm9, xmm3, [rip + .Ltq4_v]
    vfmadd213sd xmm8, xmm3, [rip + .Ltp3_v]
    vfmadd213sd xmm9, xmm3, [rip + .Ltq3_v]
    vfmadd213sd xmm8, xmm3, [rip + .Ltp2_v]
    vfmadd213sd xmm9, xmm3, [rip + .Ltq2_v]
    vfmadd213sd xmm8, xmm3, [rip + .Ltp1_v]
    vfmadd213sd xmm9, xmm3, [rip + .Ltq1_v]
    vfmadd213sd xmm8, xmm3, [rip + .Ltp0_v]
    vfmadd213sd xmm9, xmm3, xmm13
    vmulsd  xmm9, xmm2, xmm9
    vdivsd  xmm11, xmm8, xmm9           # erfcx(a)

    vxorpd  xmm0, xmm4, xmm14           # z = -s_hi
    vmulsd  xmm1, xmm0, [rip + .Linv_ln2_v]
    vroundsd xmm1, xmm1, xmm1, 8
    vcvttsd2si rax, xmm1
    vfnmadd231sd xmm0, xmm1, [rip + .Lln2_hi_v]
    vfnmadd231sd xmm0, xmm1, [rip + .Lln2_lo_v]
    vsubsd  xmm0, xmm0, xmm5
    vmulsd  xmm4, xmm0, xmm0
    vmovsd  xmm8, [rip + .Le12]
    vfmadd213sd xmm8, xmm0, [rip + .Le11]
    vfmadd213sd xmm8, xmm0, [rip + .Le10_v]
    vfmadd213sd xmm8, xmm0, [rip + .Le9_v]
    vfmadd213sd xmm8, xmm0, [rip + .Le8_v]
    vfmadd213sd xmm8, xmm0, [rip + .Le7_v]
    vfmadd213sd xmm8, xmm0, [rip + .Le6_v]
    vfmadd213sd xmm8, xmm0, [rip + .Le5_v]
    vfmadd213sd xmm8, xmm0, [rip + .Le4_v]
    vfmadd213sd xmm8, xmm0, [rip + .Le3_v]
    vfmadd213sd xmm8, xmm0, [rip + .Le2_v]
    vaddsd  xmm7, xmm13, xmm0
    vsubsd  xmm6, xmm13, xmm7
    vaddsd  xmm0, xmm6, xmm0
    vfmadd231sd xmm0, xmm4, xmm8
    vaddsd  xmm0, xmm7, xmm0
    vmulsd  xmm0, xmm0, xmm11

    mov     rcx, rax
    sar     rcx, 1
    sub     rax, rcx
    add     rcx, 1023
    add     rax, 1023
    shl     rcx, 52
    shl     rax, 52
    vmovq   xmm1, rcx
    vmovq   xmm2, rax
    vmulsd  xmm0, xmm0, xmm1
    vmulsd  xmm0, xmm0, xmm2
    jmp     r10

.Lsc_neg:
    mov     r11, 0x4017744f8f74e94b     # | -5.8635847487551684 |
    cmp     rcx, r11
    jae     .Lsc_two
    vmovq   xmm2, rcx
    mov     r11, 0x4008000000000000     # 3.0
    cmp     rcx, r11
    jb      .Lsc_mid_neg

    # -5.8636 < x <= -3.0
    vmulsd  xmm4, xmm2, xmm2
    vxorpd  xmm5, xmm4, xmm14
    vfmadd231sd xmm5, xmm2, xmm2
    vdivsd  xmm3, xmm13, xmm4
    vmovsd  xmm8, [rip + .Ltp6]
    vmovsd  xmm9, [rip + .Ltq6]
    vfmadd213sd xmm8, xmm3, [rip + .Ltp5_v]
    vfmadd213sd xmm9, xmm3, [rip + .Ltq5_v]
    vfmadd213sd xmm8, xmm3, [rip + .Ltp4_v]
    vfmadd213sd xmm9, xmm3, [rip + .Ltq4_v]
    vfmadd213sd xmm8, xmm3, [rip + .Ltp3_v]
    vfmadd213sd xmm9, xmm3, [rip + .Ltq3_v]
    vfmadd213sd xmm8, xmm3, [rip + .Ltp2_v]
    vfmadd213sd xmm9, xmm3, [rip + .Ltq2_v]
    vfmadd213sd xmm8, xmm3, [rip + .Ltp1_v]
    vfmadd213sd xmm9, xmm3, [rip + .Ltq1_v]
    vfmadd213sd xmm8, xmm3, [rip + .Ltp0_v]
    vfmadd213sd xmm9, xmm3, xmm13
    vmulsd  xmm9, xmm2, xmm9
    vdivsd  xmm11, xmm8, xmm9
    vxorpd  xmm0, xmm4, xmm14
    vmovsd  xmm1, [rip + .Lmagic_bias]
    vmovapd xmm8, xmm1
    vfmadd231sd xmm8, xmm0, [rip + .Linv_ln2_v]
    vsubsd  xmm1, xmm8, xmm1
    vpsllq  xmm8, xmm8, 52
    vfnmadd231sd xmm0, xmm1, [rip + .Lln2_hi_v]
    vfnmadd231sd xmm0, xmm1, [rip + .Lln2_lo_v]
    vsubsd  xmm0, xmm0, xmm5
    vmulsd  xmm4, xmm0, xmm0
    vmovsd  xmm9, [rip + .Le12]
    vfmadd213sd xmm9, xmm0, [rip + .Le11]
    vfmadd213sd xmm9, xmm0, [rip + .Le10_v]
    vfmadd213sd xmm9, xmm0, [rip + .Le9_v]
    vfmadd213sd xmm9, xmm0, [rip + .Le8_v]
    vfmadd213sd xmm9, xmm0, [rip + .Le7_v]
    vfmadd213sd xmm9, xmm0, [rip + .Le6_v]
    vfmadd213sd xmm9, xmm0, [rip + .Le5_v]
    vfmadd213sd xmm9, xmm0, [rip + .Le4_v]
    vfmadd213sd xmm9, xmm0, [rip + .Le3_v]
    vfmadd213sd xmm9, xmm0, [rip + .Le2_v]
    vaddsd  xmm7, xmm13, xmm0
    vsubsd  xmm6, xmm13, xmm7
    vaddsd  xmm0, xmm6, xmm0
    vfmadd231sd xmm0, xmm4, xmm9
    vaddsd  xmm0, xmm7, xmm0
    vmulsd  xmm0, xmm0, xmm8
    vmulsd  xmm0, xmm0, xmm11
    vsubsd  xmm0, xmm12, xmm0
    jmp     r10

.Lsc_mid_pos:
    xor     r9d, r9d
    jmp     .Lsc_mid_common
.Lsc_mid_neg:
    mov     r9d, 1
.Lsc_mid_common:
    vmovsd  xmm8, [rip + .Lmp7]
    vmovsd  xmm9, [rip + .Lmq7]
    vfmadd213sd xmm8, xmm2, [rip + .Lmp6_v]
    vfmadd213sd xmm9, xmm2, [rip + .Lmq6_v]
    vfmadd213sd xmm8, xmm2, [rip + .Lmp5_v]
    vfmadd213sd xmm9, xmm2, [rip + .Lmq5_v]
    vfmadd213sd xmm8, xmm2, [rip + .Lmp4_v]
    vfmadd213sd xmm9, xmm2, [rip + .Lmq4_v]
    vfmadd213sd xmm8, xmm2, [rip + .Lmp3_v]
    vfmadd213sd xmm9, xmm2, [rip + .Lmq3_v]
    vfmadd213sd xmm8, xmm2, [rip + .Lmp2_v]
    vfmadd213sd xmm9, xmm2, [rip + .Lmq2_v]
    vfmadd213sd xmm8, xmm2, [rip + .Lmp1_v]
    vfmadd213sd xmm9, xmm2, [rip + .Lmq1_v]
    vfmadd213sd xmm8, xmm2, [rip + .Lmp0_v]
    vfmadd213sd xmm9, xmm2, xmm13
    vdivsd  xmm11, xmm8, xmm9
    vmulsd  xmm4, xmm2, xmm2
    vxorpd  xmm5, xmm4, xmm14
    vfmadd231sd xmm5, xmm2, xmm2
    vxorpd  xmm0, xmm4, xmm14
    vmovsd  xmm1, [rip + .Lmagic_bias]
    vmovapd xmm8, xmm1
    vfmadd231sd xmm8, xmm0, [rip + .Linv_ln2_v]
    vsubsd  xmm1, xmm8, xmm1
    vpsllq  xmm8, xmm8, 52
    vfnmadd231sd xmm0, xmm1, [rip + .Lln2_hi_v]
    vfnmadd231sd xmm0, xmm1, [rip + .Lln2_lo_v]
    vsubsd  xmm0, xmm0, xmm5
    vmulsd  xmm4, xmm0, xmm0
    vmovsd  xmm9, [rip + .Le12]
    vfmadd213sd xmm9, xmm0, [rip + .Le11]
    vfmadd213sd xmm9, xmm0, [rip + .Le10_v]
    vfmadd213sd xmm9, xmm0, [rip + .Le9_v]
    vfmadd213sd xmm9, xmm0, [rip + .Le8_v]
    vfmadd213sd xmm9, xmm0, [rip + .Le7_v]
    vfmadd213sd xmm9, xmm0, [rip + .Le6_v]
    vfmadd213sd xmm9, xmm0, [rip + .Le5_v]
    vfmadd213sd xmm9, xmm0, [rip + .Le4_v]
    vfmadd213sd xmm9, xmm0, [rip + .Le3_v]
    vfmadd213sd xmm9, xmm0, [rip + .Le2_v]
    vaddsd  xmm7, xmm13, xmm0
    vsubsd  xmm6, xmm13, xmm7
    vaddsd  xmm0, xmm6, xmm0
    vfmadd231sd xmm0, xmm4, xmm9
    vaddsd  xmm0, xmm7, xmm0
    vmulsd  xmm0, xmm0, xmm8
    vmulsd  xmm0, xmm0, xmm11
    test    r9d, r9d
    jz      .Lsc_ret
    vsubsd  xmm0, xmm12, xmm0
.Lsc_ret:
    jmp     r10

.Lsc_small:
    vmulsd  xmm4, xmm0, xmm0
    vmovsd  xmm8, [rip + .Ls8]
    vfmadd213sd xmm8, xmm4, [rip + .Ls7_v]
    vfmadd213sd xmm8, xmm4, [rip + .Ls6_v]
    vfmadd213sd xmm8, xmm4, [rip + .Ls5_v]
    vfmadd213sd xmm8, xmm4, [rip + .Ls4_v]
    vfmadd213sd xmm8, xmm4, [rip + .Ls3_v]
    vfmadd213sd xmm8, xmm4, [rip + .Ls2_v]
    vfmadd213sd xmm8, xmm4, [rip + .Ls1_v]
    vfmadd213sd xmm8, xmm4, [rip + .Ls0_v]
    vmulsd  xmm4, xmm0, xmm4
    vmulsd  xmm2, xmm0, [rip + .Lc0_hi_v]
    vxorpd  xmm2, xmm2, xmm14
    vaddsd  xmm6, xmm13, xmm2
    vsubsd  xmm7, xmm13, xmm6
    vaddsd  xmm2, xmm7, xmm2
    vmulsd  xmm0, xmm0, [rip + .Lc0_lo_v]
    vfmadd231sd xmm0, xmm4, xmm8
    vsubsd  xmm2, xmm2, xmm0
    vaddsd  xmm0, xmm6, xmm2
    jmp     r10

.Lsc_two:
    vmovsd  xmm0, [rip + .Ltwo]
    jmp     r10
.Lsc_zero:
    vxorpd  xmm0, xmm0, xmm0
    jmp     r10
.Lsc_nan:
    mov     rcx, 0x0008000000000000
    or      rax, rcx
    vmovq   xmm0, rax
    jmp     r10

.section .rodata
.p2align 5
.Lhalf_m1_v:     .quad 0x3fdfffffffffffff, 0x3fdfffffffffffff, 0x3fdfffffffffffff, 0x3fdfffffffffffff
.Lthree_m1_v:    .quad 0x4007ffffffffffff, 0x4007ffffffffffff, 0x4007ffffffffffff, 0x4007ffffffffffff
.Ltail_max_m1_v: .quad 0x403a8a3d70a3d709, 0x403a8a3d70a3d709, 0x403a8a3d70a3d709, 0x403a8a3d70a3d709
.Lc0_hi_v:       .quad 0x3ff20dd750429b6d, 0x3ff20dd750429b6d, 0x3ff20dd750429b6d, 0x3ff20dd750429b6d
.Lc0_lo_v:       .quad 0x3c71ae3a914fed80, 0x3c71ae3a914fed80, 0x3c71ae3a914fed80, 0x3c71ae3a914fed80
.Ls0_v:          .quad 0xbfd812746b0379e7, 0xbfd812746b0379e7, 0xbfd812746b0379e7, 0xbfd812746b0379e7
.Ls1_v:          .quad 0x3fbce2f21a042bcf, 0x3fbce2f21a042bcf, 0x3fbce2f21a042bcf, 0x3fbce2f21a042bcf
.Ls2_v:          .quad 0xbf9b82ce31286cbc, 0xbf9b82ce31286cbc, 0xbf9b82ce31286cbc, 0xbf9b82ce31286cbc
.Ls3_v:          .quad 0x3f7565bcd0d2ff6e, 0x3f7565bcd0d2ff6e, 0x3f7565bcd0d2ff6e, 0x3f7565bcd0d2ff6e
.Ls4_v:          .quad 0xbf4c02db335c071d, 0xbf4c02db335c071d, 0xbf4c02db335c071d, 0xbf4c02db335c071d
.Ls5_v:          .quad 0x3f1f9a2dd9e25187, 0x3f1f9a2dd9e25187, 0x3f1f9a2dd9e25187, 0x3f1f9a2dd9e25187
.Ls6_v:          .quad 0xbeef4c2b861c2c9c, 0xbeef4c2b861c2c9c, 0xbeef4c2b861c2c9c, 0xbeef4c2b861c2c9c
.Ls7_v:          .quad 0x3ebb7f36af42c55e, 0x3ebb7f36af42c55e, 0x3ebb7f36af42c55e, 0x3ebb7f36af42c55e
.Lmp0_v:         .quad 0x3ff00000000405fc, 0x3ff00000000405fc, 0x3ff00000000405fc, 0x3ff00000000405fc
.Lmp1_v:         .quad 0x3ff77282def20298, 0x3ff77282def20298, 0x3ff77282def20298, 0x3ff77282def20298
.Lmp2_v:         .quad 0x3ff13ff0b0437899, 0x3ff13ff0b0437899, 0x3ff13ff0b0437899, 0x3ff13ff0b0437899
.Lmp3_v:         .quad 0x3fde6d7485a8bf5e, 0x3fde6d7485a8bf5e, 0x3fde6d7485a8bf5e, 0x3fde6d7485a8bf5e
.Lmp4_v:         .quad 0x3fc0c14932753139, 0x3fc0c14932753139, 0x3fc0c14932753139, 0x3fc0c14932753139
.Lmp5_v:         .quad 0x3f95c3102874ed53, 0x3f95c3102874ed53, 0x3f95c3102874ed53, 0x3f95c3102874ed53
.Lmp6_v:         .quad 0x3f5a46d3d84f3d39, 0x3f5a46d3d84f3d39, 0x3f5a46d3d84f3d39, 0x3f5a46d3d84f3d39
.Lmq1_v:         .quad 0x4004c02d17bb2866, 0x4004c02d17bb2866, 0x4004c02d17bb2866, 0x4004c02d17bb2866
.Lmq2_v:         .quad 0x40080a1e74f1089e, 0x40080a1e74f1089e, 0x40080a1e74f1089e, 0x40080a1e74f1089e
.Lmq3_v:         .quad 0x4000324c955141bc, 0x4000324c955141bc, 0x4000324c955141bc, 0x4000324c955141bc
.Lmq4_v:         .quad 0x3feb92a1cb0c8ced, 0x3feb92a1cb0c8ced, 0x3feb92a1cb0c8ced, 0x3feb92a1cb0c8ced
.Lmq5_v:         .quad 0x3fcde0a0a938c3c0, 0x3fcde0a0a938c3c0, 0x3fcde0a0a938c3c0, 0x3fcde0a0a938c3c0
.Lmq6_v:         .quad 0x3fa34964a6370591, 0x3fa34964a6370591, 0x3fa34964a6370591, 0x3fa34964a6370591
.Ltp0_v:         .quad 0x3fe20dd750429b6d, 0x3fe20dd750429b6d, 0x3fe20dd750429b6d, 0x3fe20dd750429b6d
.Ltp1_v:         .quad 0x402eb4d9e66082ba, 0x402eb4d9e66082ba, 0x402eb4d9e66082ba, 0x402eb4d9e66082ba
.Ltp2_v:         .quad 0x4061f71c3e327fbf, 0x4061f71c3e327fbf, 0x4061f71c3e327fbf, 0x4061f71c3e327fbf
.Ltp3_v:         .quad 0x4081a94c23bc30a2, 0x4081a94c23bc30a2, 0x4081a94c23bc30a2, 0x4081a94c23bc30a2
.Ltp4_v:         .quad 0x408c606d3813ffe4, 0x408c606d3813ffe4, 0x408c606d3813ffe4, 0x408c606d3813ffe4
.Ltp5_v:         .quad 0x407dcde6fe35282c, 0x407dcde6fe35282c, 0x407dcde6fe35282c, 0x407dcde6fe35282c
.Ltq1_v:         .quad 0x403bb67f7aa5689f, 0x403bb67f7aa5689f, 0x403bb67f7aa5689f, 0x403bb67f7aa5689f
.Ltq2_v:         .quad 0x4070bd8ef77a6a22, 0x4070bd8ef77a6a22, 0x4070bd8ef77a6a22, 0x4070bd8ef77a6a22
.Ltq3_v:         .quad 0x409172f3a0c26ceb, 0x409172f3a0c26ceb, 0x409172f3a0c26ceb, 0x409172f3a0c26ceb
.Ltq4_v:         .quad 0x409f7175f26bc2ef, 0x409f7175f26bc2ef, 0x409f7175f26bc2ef, 0x409f7175f26bc2ef
.Ltq5_v:         .quad 0x40954ef23782463e, 0x40954ef23782463e, 0x40954ef23782463e, 0x40954ef23782463e
.Linv_ln2_v:     .quad 0x3ff71547652b82fe, 0x3ff71547652b82fe, 0x3ff71547652b82fe, 0x3ff71547652b82fe
.Lln2_hi_v:      .quad 0x3fe62e42fefa3000, 0x3fe62e42fefa3000, 0x3fe62e42fefa3000, 0x3fe62e42fefa3000
.Lln2_lo_v:      .quad 0x3d53de6af278ece6, 0x3d53de6af278ece6, 0x3d53de6af278ece6, 0x3d53de6af278ece6
.Le2_v:          .quad 0x3fe0000000000000, 0x3fe0000000000000, 0x3fe0000000000000, 0x3fe0000000000000
.Le3_v:          .quad 0x3fc555555555555d, 0x3fc555555555555d, 0x3fc555555555555d, 0x3fc555555555555d
.Le4_v:          .quad 0x3fa555555555555a, 0x3fa555555555555a, 0x3fa555555555555a, 0x3fa555555555555a
.Le5_v:          .quad 0x3f81111111110326, 0x3f81111111110326, 0x3f81111111110326, 0x3f81111111110326
.Le6_v:          .quad 0x3f56c16c16c09b31, 0x3f56c16c16c09b31, 0x3f56c16c16c09b31, 0x3f56c16c16c09b31
.Le7_v:          .quad 0x3f2a01a01ac341d6, 0x3f2a01a01ac341d6, 0x3f2a01a01ac341d6, 0x3f2a01a01ac341d6
.Le8_v:          .quad 0x3efa01a022d9af27, 0x3efa01a022d9af27, 0x3efa01a022d9af27, 0x3efa01a022d9af27
.Le9_v:          .quad 0x3ec71ddfd4e9603d, 0x3ec71ddfd4e9603d, 0x3ec71ddfd4e9603d, 0x3ec71ddfd4e9603d
.Le10_v:         .quad 0x3e927e30d8f13aa1, 0x3e927e30d8f13aa1, 0x3e927e30d8f13aa1, 0x3e927e30d8f13aa1
.p2align 3
.Labs_mask:   .quad 0x7fffffffffffffff
.Lsign_bit:   .quad 0x8000000000000000
.Lhalf:       .quad 0x3fe0000000000000
.Lone:        .quad 0x3ff0000000000000
.Ltwo:        .quad 0x4000000000000000
.Lmagic_bias: .quad 0x43380000000003ff
.Ls8:         .quad 0xbe83d8e8315e4dde
.Lmp7:        .quad 0xbe10ee8a2eb995b0
.Lmq7:        .quad 0x3f67495a8313ab54
.Ltp6:        .quad 0x4041d3ea304fc08c
.Ltq6:        .quad 0x406c7cf8610db110
.Le11:        .quad 0x3e5af5ec83abb276
.Le12:        .quad 0x3e2235e8a2aac2ab

.section .note.GNU-stack,"",@progbits
