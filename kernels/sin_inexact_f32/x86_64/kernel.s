.intel_syntax noprefix
# void sin_inexact_f32(const float *x, float *out, size_t n);
#
# rdi = x, rsi = out, rdx = n. out[i] = sin(x[i]) within 1 ULP of exact
# (<= 2 ULP vs NumPy).
#
# Clean-room IEEE-754 single-precision sine with no dependency on any C
# library. Identical structure to cos_inexact_f32:
#   - Fast path (0 <= |x| < 16384.0f): 4-term exact Cody-Waite reduction
#     modulo pi/2 (10+10+10+24 bits) with one Knuth TwoSum and FastTwoSum,
#     branchless unified degree-4-in-r^2 polynomial selecting sine (q even) or
#     cosine (q odd), and neg_mask = ((q & 2) << 30) ^ sign(x) so sin(-0) = -0.
#   - Slow path: exact 192-bit Payne-Hanek in float64 for |x| >= 16384.0f.

.text
.globl sin_inexact_f32
.type sin_inexact_f32, @function
.p2align 4
sin_inexact_f32:
    push    r12
    xor     r12d, r12d                  # sticky deferred flags: bit0=INVALID, bit1=UNDERFLOW
    vbroadcastss ymm15, [rip + .Labs_mask]
    vbroadcastss ymm14, [rip + .Lfast_lim_m1]
    vbroadcastss ymm13, [rip + .Linv_pi2]
    vbroadcastss ymm12, [rip + .Lmagic]
    vbroadcastss ymm11, [rip + .Lpi2_1]

    cmp     rdx, 8
    jb      .Ltail

.p2align 4
.Lvec8:
    vmovups ymm0, [rdi]                 # x
    vandps  ymm4, ymm0, [rip + .Lsign_bit_v] # sign(x)
    vandps  ymm0, ymm0, ymm15           # ax = |x|
    vpcmpgtd ymm1, ymm0, ymm14          # ax >= 16384.0f
    vptest  ymm1, ymm1
    jnz     .Lvec8_patch

    vmovaps ymm1, ymm12
    vfmadd231ps ymm1, ymm0, ymm13       # km
    vsubps  ymm2, ymm1, ymm12           # k

    # pick_sin = ((q & 1) == 0); neg_mask = ((q & 2) << 30) ^ sign(x).
    vpslld  ymm3, ymm1, 31
    vpsrad  ymm3, ymm3, 31
    vpcmpeqd ymm5, ymm5, ymm5
    vpxor   ymm3, ymm3, ymm5            # all-1s iff q even
    vpslld  ymm5, ymm1, 30
    vandps  ymm5, ymm5, [rip + .Lsign_bit_v]
    vxorps  ymm4, ymm4, ymm5            # neg_mask

    # 4-term Cody-Waite + one Knuth TwoSum + FastTwoSum.
    vfnmadd231ps ymm0, ymm2, ymm11
    vfnmadd231ps ymm0, ymm2, [rip + .Lpi2_2_v]
    vxorps  ymm5, ymm5, ymm5
    vsubps  ymm5, ymm5, ymm2
    vmulps  ymm6, ymm5, [rip + .Lpi2_3_v]
    vaddps  ymm7, ymm0, ymm6
    vsubps  ymm8, ymm7, ymm0
    vsubps  ymm9, ymm7, ymm8
    vsubps  ymm0, ymm0, ymm9
    vsubps  ymm6, ymm6, ymm8
    vaddps  ymm0, ymm0, ymm6
    vfnmadd231ps ymm0, ymm2, [rip + .Lpi2_4_v]
    vaddps  ymm5, ymm7, ymm0            # r
    vsubps  ymm7, ymm7, ymm5
    vaddps  ymm0, ymm7, ymm0            # rl

    vmulps  ymm2, ymm5, ymm5            # r2
    vmulps  ymm6, ymm2, ymm2            # r4
    vmulps  ymm7, ymm5, ymm2            # r3

    vmovaps ymm8,  [rip + .Lc10_v]
    vblendvps ymm8,  ymm8,  [rip + .Ls9_v], ymm3
    vmovaps ymm9,  [rip + .Lc6_v]
    vblendvps ymm9,  ymm9,  [rip + .Ls5_v], ymm3
    vfmadd213ps ymm8, ymm6, ymm9
    vmovaps ymm9,  [rip + .Lc8_v]
    vblendvps ymm9,  ymm9,  [rip + .Ls7_v], ymm3
    vmovaps ymm10, [rip + .Lc4_v]
    vblendvps ymm10, ymm10, [rip + .Ls3_v], ymm3
    vfmadd213ps ymm9, ymm6, ymm10
    vfmadd213ps ymm8, ymm2, ymm9

    vmulps  ymm2, ymm2, [rip + .Lneg_half_v]
    vmovaps ymm10, [rip + .Lone_v]
    vaddps  ymm9, ymm10, ymm2
    vsubps  ymm10, ymm10, ymm9
    vaddps  ymm10, ymm10, ymm2
    vfnmadd231ps ymm10, ymm5, ymm0

    vblendvps ymm2, ymm9, ymm5, ymm3
    vblendvps ymm6, ymm6, ymm7, ymm3
    vblendvps ymm0, ymm10, ymm0, ymm3
    vfmadd231ps ymm0, ymm6, ymm8
    vaddps  ymm0, ymm2, ymm0
    vxorps  ymm0, ymm0, ymm4

    vmovups [rsi], ymm0
    add     rdi, 32
    add     rsi, 32
    sub     rdx, 8
    cmp     rdx, 8
    jae     .Lvec8

.Ltail:
    test    rdx, rdx
    jz      .Ldone
.Ltail_loop:
    vmovss  xmm0, [rdi]
    lea     r10, [rip + .Ltail_ret]
    jmp     .Lscalar
.Ltail_ret:
    vmovss  [rsi], xmm0
    add     rdi, 4
    add     rsi, 4
    dec     rdx
    jnz     .Ltail_loop

.Ldone:
    test    r12d, 1
    jz      .Ldone_no_inv
    vxorps  xmm0, xmm0, xmm0
    vdivss  xmm0, xmm0, xmm0            # raise deferred FE_INVALID once
.Ldone_no_inv:
    test    r12d, 2
    jz      .Ldone_no_uf
    vmovss  xmm0, [rip + .Lflt_min]
    vmulss  xmm0, xmm0, xmm0            # raise deferred FE_UNDERFLOW once
.Ldone_no_uf:
    pop     r12
    vzeroupper
    ret

.Lvec8_patch:
    # Reload signed original inputs before any store (safe even when out == x).
    vmovups ymm0, [rdi]
    vmovups [rsp - 64], ymm0
    vandps  ymm1, ymm0, ymm15           # ax = |x|
    vpcmpgtd ymm2, ymm1, ymm14          # ge16: |x| >= 16384.0f (incl inf, NaN)
    vbroadcastss ymm3, [rip + .Lmed_lim_m1]
    vpcmpgtd ymm3, ymm1, ymm3           # huge: |x| >= 2^28 (incl inf, NaN)
    vmovmskps eax, ymm2
    vmovmskps ecx, ymm3
    mov     [rsp - 76], ecx             # save huge_mask
    cmp     eax, ecx
    jne     .Lvec8_p_f64

    # --- Path A: f32 fast path (only huge/inf/NaN lanes sanitized to +0.0f) ---
    vandnps ymm0, ymm3, ymm0
    vandps  ymm4, ymm0, [rip + .Lsign_bit_v]
    vandps  ymm0, ymm0, ymm15
    vmovaps ymm1, ymm12
    vfmadd231ps ymm1, ymm0, ymm13
    vsubps  ymm2, ymm1, ymm12
    vpslld  ymm3, ymm1, 31
    vpsrad  ymm3, ymm3, 31
    vpcmpeqd ymm5, ymm5, ymm5
    vpxor   ymm3, ymm3, ymm5
    vpslld  ymm5, ymm1, 30
    vandps  ymm5, ymm5, [rip + .Lsign_bit_v]
    vxorps  ymm4, ymm4, ymm5
    vfnmadd231ps ymm0, ymm2, ymm11
    vfnmadd231ps ymm0, ymm2, [rip + .Lpi2_2_v]
    vxorps  ymm5, ymm5, ymm5
    vsubps  ymm5, ymm5, ymm2
    vmulps  ymm6, ymm5, [rip + .Lpi2_3_v]
    vaddps  ymm7, ymm0, ymm6
    vsubps  ymm8, ymm7, ymm0
    vsubps  ymm9, ymm7, ymm8
    vsubps  ymm0, ymm0, ymm9
    vsubps  ymm6, ymm6, ymm8
    vaddps  ymm0, ymm0, ymm6
    vfnmadd231ps ymm0, ymm2, [rip + .Lpi2_4_v]
    vaddps  ymm5, ymm7, ymm0
    vsubps  ymm7, ymm7, ymm5
    vaddps  ymm0, ymm7, ymm0
    vmulps  ymm2, ymm5, ymm5
    vmulps  ymm6, ymm2, ymm2
    vmulps  ymm7, ymm5, ymm2
    vmovaps ymm8,  [rip + .Lc10_v]
    vblendvps ymm8,  ymm8,  [rip + .Ls9_v], ymm3
    vmovaps ymm9,  [rip + .Lc6_v]
    vblendvps ymm9,  ymm9,  [rip + .Ls5_v], ymm3
    vfmadd213ps ymm8, ymm6, ymm9
    vmovaps ymm9,  [rip + .Lc8_v]
    vblendvps ymm9,  ymm9,  [rip + .Ls7_v], ymm3
    vmovaps ymm10, [rip + .Lc4_v]
    vblendvps ymm10, ymm10, [rip + .Ls3_v], ymm3
    vfmadd213ps ymm9, ymm6, ymm10
    vfmadd213ps ymm8, ymm2, ymm9
    vmulps  ymm2, ymm2, [rip + .Lneg_half_v]
    vmovaps ymm10, [rip + .Lone_v]
    vaddps  ymm9, ymm10, ymm2
    vsubps  ymm10, ymm10, ymm9
    vaddps  ymm10, ymm10, ymm2
    vfnmadd231ps ymm10, ymm5, ymm0
    vblendvps ymm2, ymm9, ymm5, ymm3
    vblendvps ymm6, ymm6, ymm7, ymm3
    vblendvps ymm0, ymm10, ymm0, ymm3
    vfmadd231ps ymm0, ymm6, ymm8
    vaddps  ymm0, ymm2, ymm0
    vxorps  ymm0, ymm0, ymm4
    jmp     .Lvec8_p_specials

    # --- Path B: vectorized float64 3-term Cody-Waite for |x| < 2^28 ---
.Lvec8_p_f64:
    # Defer FE_UNDERFLOW if any lane is a nonzero subnormal (0 < |x| < 2^-126).
    vbroadcastss ymm4, [rip + .Lint_one_v]
    vpsubd  ymm4, ymm1, ymm4
    vbroadcastss ymm5, [rip + .Lsub_span_m1]
    vpminud ymm5, ymm4, ymm5
    vpcmpeqd ymm5, ymm5, ymm4
    vptest  ymm5, ymm5
    jz      .Lvec8_p_f64_nosub
    or      r12d, 2                     # defer FE_UNDERFLOW
.Lvec8_p_f64_nosub:

    vandnps ymm0, ymm3, ymm1            # sanitized ax
    vcvtps2pd ymm4, xmm0                # lanes 0..3
    vextractf128 xmm1, ymm0, 1
    vcvtps2pd ymm5, xmm1                # lanes 4..7

    vbroadcastsd ymm10, [rip + .Linv_pi2_d]
    vmulpd  ymm6, ymm4, ymm10
    vmulpd  ymm7, ymm5, ymm10
    vroundpd ymm6, ymm6, 0              # k03
    vroundpd ymm7, ymm7, 0              # k47

    vbroadcastsd ymm10, [rip + .Lp1_d]
    vfnmadd231pd ymm4, ymm6, ymm10
    vfnmadd231pd ymm5, ymm7, ymm10
    vbroadcastsd ymm10, [rip + .Lp2_d]
    vfnmadd231pd ymm4, ymm6, ymm10
    vfnmadd231pd ymm5, ymm7, ymm10
    vbroadcastsd ymm10, [rip + .Lp3_d]
    vfnmadd231pd ymm4, ymm6, ymm10      # r03
    vfnmadd231pd ymm5, ymm7, ymm10      # r47

    # Quadrant flags: pick_sin = ((q & 1) == 0); neg_d = ((q & 2) << 62).
    vcvtpd2dq xmm6, ymm6
    vcvtpd2dq xmm7, ymm7
    vpmovsxdq ymm6, xmm6
    vpmovsxdq ymm7, xmm7
    vpcmpeqd ymm14, ymm14, ymm14
    vpsllq  ymm8, ymm6, 63
    vpsllq  ymm9, ymm7, 63
    vpxor   ymm8, ymm8, ymm14           # pick_sin03 (bit 63 = 1 iff q even)
    vpxor   ymm9, ymm9, ymm14           # pick_sin47
    vpsllq  ymm6, ymm6, 62
    vpsllq  ymm7, ymm7, 62
    vbroadcastsd ymm14, [rip + .Lsign_d]
    vandpd  ymm6, ymm6, ymm14           # neg_d03
    vandpd  ymm7, ymm7, ymm14           # neg_d47

    vmulpd  ymm10, ymm4, ymm4           # r2_03
    vmulpd  ymm11, ymm5, ymm5           # r2_47

    vbroadcastsd ymm14, [rip + .Lds11]
    vbroadcastsd ymm15, [rip + .Ldc12]
    vblendvpd ymm12, ymm15, ymm14, ymm8
    vblendvpd ymm13, ymm15, ymm14, ymm9

    vbroadcastsd ymm14, [rip + .Lds9]
    vbroadcastsd ymm15, [rip + .Ldc10]
    vblendvpd ymm0, ymm15, ymm14, ymm8
    vblendvpd ymm1, ymm15, ymm14, ymm9
    vfmadd213pd ymm12, ymm10, ymm0
    vfmadd213pd ymm13, ymm11, ymm1

    vbroadcastsd ymm14, [rip + .Lds7]
    vbroadcastsd ymm15, [rip + .Ldc8]
    vblendvpd ymm0, ymm15, ymm14, ymm8
    vblendvpd ymm1, ymm15, ymm14, ymm9
    vfmadd213pd ymm12, ymm10, ymm0
    vfmadd213pd ymm13, ymm11, ymm1

    vbroadcastsd ymm14, [rip + .Lds5]
    vbroadcastsd ymm15, [rip + .Ldc6]
    vblendvpd ymm0, ymm15, ymm14, ymm8
    vblendvpd ymm1, ymm15, ymm14, ymm9
    vfmadd213pd ymm12, ymm10, ymm0
    vfmadd213pd ymm13, ymm11, ymm1

    vbroadcastsd ymm14, [rip + .Lds3]
    vbroadcastsd ymm15, [rip + .Ldc4]
    vblendvpd ymm0, ymm15, ymm14, ymm8
    vblendvpd ymm1, ymm15, ymm14, ymm9
    vfmadd213pd ymm12, ymm10, ymm0      # poly03
    vfmadd213pd ymm13, ymm11, ymm1      # poly47

    vbroadcastsd ymm14, [rip + .Lneg_half_d]
    vbroadcastsd ymm15, [rip + .Lone_d]
    vmovapd ymm0, ymm12
    vmovapd ymm1, ymm13
    vfmadd213pd ymm0, ymm10, ymm14      # -0.5 + r2*poly03
    vfmadd213pd ymm1, ymm11, ymm14      # -0.5 + r2*poly47
    vfmadd213pd ymm0, ymm10, ymm15      # cos03
    vfmadd213pd ymm1, ymm11, ymm15      # cos47
    vmulpd  ymm10, ymm10, ymm4          # r3_03
    vmulpd  ymm11, ymm11, ymm5          # r3_47
    vfmadd231pd ymm4, ymm10, ymm12      # sin03
    vfmadd231pd ymm5, ymm11, ymm13      # sin47
    vblendvpd ymm4, ymm0, ymm4, ymm8    # res03
    vblendvpd ymm5, ymm1, ymm5, ymm9    # res47
    vxorpd  ymm4, ymm4, ymm6
    vxorpd  ymm5, ymm5, ymm7
    vcvtpd2ps xmm0, ymm4
    vcvtpd2ps xmm1, ymm5
    vinsertf128 ymm0, ymm0, xmm1, 1

    # Restore original sign(x) for sin (preserves sin(-0.0) = -0.0).
    vmovups ymm1, [rsp - 64]
    vandps  ymm1, ymm1, [rip + .Lsign_bit_v]
    vxorps  ymm0, ymm0, ymm1

    # Restore ymm11..ymm15 constants.
    vbroadcastss ymm15, [rip + .Labs_mask]
    vbroadcastss ymm14, [rip + .Lfast_lim_m1]
    vbroadcastss ymm13, [rip + .Linv_pi2]
    vbroadcastss ymm12, [rip + .Lmagic]
    vbroadcastss ymm11, [rip + .Lpi2_1]

.Lvec8_p_specials:
    vmovups ymm2, [rsp - 64]            # orig signed x
    mov     r8d, [rsp - 76]             # remaining huge_mask
    vandps  ymm4, ymm2, ymm15           # |orig_x|

    # NaNs -> masked x + x (quiets sNaN + FE_INVALID, preserves payload).
    vbroadcastss ymm5, [rip + .Linf_bits]
    vpcmpgtd ymm6, ymm4, ymm5           # nan
    vmovmskps eax, ymm6
    test    eax, eax
    jz      .Lvec8_p_no_nan
    vandps  ymm7, ymm2, ymm6
    vaddps  ymm7, ymm7, ymm7
    vblendvps ymm0, ymm0, ymm7, ymm6
    not     eax
    and     r8d, eax
.Lvec8_p_no_nan:

    # ±inf -> qNaN + deferred FE_INVALID.
    vpcmpeqd ymm6, ymm4, ymm5           # inf
    vmovmskps eax, ymm6
    test    eax, eax
    jz      .Lvec8_p_no_inf
    or      r12d, 1                     # defer FE_INVALID
    vbroadcastss ymm7, [rip + .Lqnan]
    vblendvps ymm0, ymm0, ymm7, ymm6
    not     eax
    and     r8d, eax
.Lvec8_p_no_inf:

    vmovups [rsi], ymm0

    # Patch only remaining finite |x| >= 2^28 lanes with Payne-Hanek.
    test    r8d, r8d
    jz      .Lvec8_p_done
    mov     ecx, r8d
.Lvec8_p_loop:
    bsf     r9d, ecx
    lea     r8d, [rcx - 1]
    and     ecx, r8d
    vmovss  xmm0, [rsp - 64 + r9*4]
    mov     [rsp - 72], r9
    lea     r10, [rip + .Lvec8_p_ret]
    jmp     .Lscalar
.Lvec8_p_ret:
    mov     r9, [rsp - 72]
    vmovss  [rsi + r9*4], xmm0
    test    ecx, ecx
    jnz     .Lvec8_p_loop

.Lvec8_p_done:
    add     rdi, 32
    add     rsi, 32
    sub     rdx, 8
    cmp     rdx, 8
    jae     .Lvec8
    jmp     .Ltail

# ---------------------------------------------------------------------------
# Scalar fallback: xmm0 = x -> xmm0 = sin(x), returns via jmp r10.
# ---------------------------------------------------------------------------
.Lscalar:
    vmovd   r9d, xmm0                   # original bits (keep sign)
    mov     eax, r9d
    and     eax, 0x7fffffff
    cmp     eax, 0x7f800000
    jae     .Lsc_inf_nan
    cmp     eax, 0x46800000
    jae     .Lsc_ph

    vmovd   xmm0, eax
    vmovaps xmm1, xmm12
    vfmadd231ss xmm1, xmm0, xmm13
    vsubss  xmm2, xmm1, xmm12
    vmovd   r8d, xmm1
    and     r8d, 3
    vfnmadd231ss xmm0, xmm2, xmm11
    vfnmadd231ss xmm0, xmm2, [rip + .Lpi2_2]
    vxorps  xmm3, xmm3, xmm3
    vsubss  xmm3, xmm3, xmm2
    vmulss  xmm3, xmm3, [rip + .Lpi2_3]
    vaddss  xmm4, xmm0, xmm3
    vsubss  xmm5, xmm4, xmm0
    vsubss  xmm6, xmm4, xmm5
    vsubss  xmm0, xmm0, xmm6
    vsubss  xmm3, xmm3, xmm5
    vaddss  xmm0, xmm0, xmm3
    vfnmadd231ss xmm0, xmm2, [rip + .Lpi2_4]
    vaddss  xmm1, xmm4, xmm0
    vmulss  xmm3, xmm1, xmm1            # match .Lvec8 FE_UNDERFLOW on tiny/subnormal r
    vsubss  xmm4, xmm4, xmm1
    vaddss  xmm2, xmm4, xmm0
    vcvtss2sd xmm0, xmm0, xmm1
    vcvtss2sd xmm1, xmm1, xmm2
    vaddsd  xmm0, xmm0, xmm1
    jmp     .Lsc_eval_d

.Lsc_inf_nan:
    je      .Lsc_inf
    vaddss  xmm0, xmm0, xmm0
    jmp     r10
.Lsc_inf:
    vsubss  xmm0, xmm0, xmm0
    jmp     r10

.Lsc_ph:
    mov     [rsp - 8], rdx
    mov     [rsp - 16], rcx
    mov     [rsp - 24], r10
    mov     [rsp - 32], r9
    vmovd   xmm0, eax
    vcvtss2sd xmm0, xmm0, xmm0
    vmovq   rax, xmm0
    mov     rcx, rax
    shr     rcx, 52
    sub     rcx, 1013
    mov     r9, 0x000fffffffffffff
    and     r9, rax
    mov     r8, 0x0010000000000000
    or      r9, r8

    mov     r10, rcx
    shr     r10, 6
    and     ecx, 63
    lea     r8, [rip + .Ltwo_over_pi]
    mov     rax, [r8 + r10*8]
    mov     r11, [r8 + r10*8 + 8]
    mov     rdx, [r8 + r10*8 + 16]
    mov     r8,  [r8 + r10*8 + 24]
    test    ecx, ecx
    jz      .Lph_aligned
    shld    rax, r11, cl
    shld    r11, rdx, cl
    shld    rdx, r8, cl
.Lph_aligned:
    mov     r10, rdx
    mov     r8, rax
    mov     rax, r9
    mul     r10
    mov     r10, rdx
    mov     rax, r9
    mul     r11
    add     rax, r10
    adc     rdx, 0
    mov     r10, rax
    mov     r11, rdx
    imul    r8, r9
    add     r8, r11

    mov     rax, r8
    shr     rax, 62
    mov     r11, 0x3fffffffffffffff
    and     r8, r11
    xor     r9d, r9d
    mov     rcx, 0x2000000000000000
    test    r8, rcx
    jz      .Lph_norm
    inc     eax
    and     eax, 3
    mov     r9d, 1
    neg     r10
    sbb     rcx, rcx
    neg     r8
    add     r8, rcx
    and     r8, r11

.Lph_norm:
    test    r8, r8
    jz      .Lph_f0_zero
    lzcnt   rcx, r8
    shld    r8, r10, cl
    mov     rdx, 1024
    sub     rdx, rcx
    jmp     .Lph_to_fp
.Lph_f0_zero:
    test    r10, r10
    jz      .Lph_zero
    lzcnt   rcx, r10
    shl     r10, cl
    mov     r8, r10
    mov     rdx, 962
    sub     rdx, rcx
.Lph_to_fp:
    shr     r8, 11
    mov     rcx, 0x000fffffffffffff
    and     r8, rcx
    shl     rdx, 52
    or      r8, rdx
    vmovq   xmm0, r8
    test    r9d, r9d
    jz      .Lph_mul_pi2
    vxorpd  xmm0, xmm0, [rip + .Lsign_d]
    jmp     .Lph_mul_pi2
.Lph_zero:
    vxorpd  xmm0, xmm0, xmm0
.Lph_mul_pi2:
    vmulsd  xmm0, xmm0, [rip + .Lpi2_d]
    mov     r8d, eax
    mov     rdx, [rsp - 8]
    mov     rcx, [rsp - 16]
    mov     r10, [rsp - 24]
    mov     r9,  [rsp - 32]

.Lsc_eval_d:
    vmulsd  xmm1, xmm0, xmm0
    test    r8d, 1
    jnz     .Lsc_cos_d
    vmovsd  xmm2, [rip + .Lds11]
    vfmadd213sd xmm2, xmm1, [rip + .Lds9]
    vfmadd213sd xmm2, xmm1, [rip + .Lds7]
    vfmadd213sd xmm2, xmm1, [rip + .Lds5]
    vfmadd213sd xmm2, xmm1, [rip + .Lds3]
    vmulsd  xmm1, xmm1, xmm0
    vfmadd231sd xmm0, xmm2, xmm1
    jmp     .Lsc_qsign
.Lsc_cos_d:
    vmovsd  xmm2, [rip + .Ldc12]
    vfmadd213sd xmm2, xmm1, [rip + .Ldc10]
    vfmadd213sd xmm2, xmm1, [rip + .Ldc8]
    vfmadd213sd xmm2, xmm1, [rip + .Ldc6]
    vfmadd213sd xmm2, xmm1, [rip + .Ldc4]
    vfmadd213sd xmm2, xmm1, [rip + .Lneg_half_d]
    vfmadd213sd xmm2, xmm1, [rip + .Lone_d]
    vmovaps xmm0, xmm2
.Lsc_qsign:
    vcvtsd2ss xmm0, xmm0, xmm0
    vmovd   eax, xmm0
    shl     r8d, 30
    and     r8d, 0x80000000
    and     r9d, 0x80000000
    xor     r8d, r9d
    xor     eax, r8d
    vmovd   xmm0, eax
    jmp     r10

.section .rodata
.p2align 5
.Lsign_bit_v: .fill 8, 4, 0x80000000
.Lpi2_2_v:    .fill 8, 4, 0x39fd8000
.Lpi2_3_v:    .fill 8, 4, 0x34a88000
.Lpi2_4_v:    .fill 8, 4, 0x2e85a309
.Ls3_v:       .fill 8, 4, 0xbe2aaaab
.Ls5_v:       .fill 8, 4, 0x3c088884
.Ls7_v:       .fill 8, 4, 0xb95007d7
.Ls9_v:       .fill 8, 4, 0x36366dc8
.Lc4_v:       .fill 8, 4, 0x3d2aaaab
.Lc6_v:       .fill 8, 4, 0xbab60b5c
.Lc8_v:       .fill 8, 4, 0x37d00890
.Lc10_v:      .fill 8, 4, 0xb4921563
.Lneg_half_v: .fill 8, 4, 0xbf000000
.Lone_v:      .fill 8, 4, 0x3f800000
.p2align 2
.Labs_mask:    .long 0x7fffffff
.Lfast_lim_m1: .long 0x467fffff
.Lmed_lim_m1:  .long 0x4d7fffff
.Linf_bits:    .long 0x7f800000
.Lqnan:        .long 0x7fc00000
.Lflt_min:     .long 0x00800000
.Lint_one_v:   .long 1
.Lsub_span_m1: .long 0x007ffffe
.Linv_pi2:     .long 0x3f22f983
.Lmagic:       .long 0x4b400000
.Lpi2_1:       .long 0x3fc90000
.Lpi2_2:       .long 0x39fd8000
.Lpi2_3:       .long 0x34a88000
.Lpi2_4:       .long 0x2e85a309
.p2align 4
.Lsign_d:     .quad 0x8000000000000000, 0
.Linv_pi2_d:  .quad 0x3fe45f306dc9c883
.Lp1_d:       .quad 0x3ff921fb60000000
.Lp2_d:       .quad 0xbe6777a5c0000000
.Lp3_d:       .quad 0xbcdee59d9cceba40
.Lpi2_d:      .quad 0x3ff921fb54442d18
.Lone_d:      .quad 0x3ff0000000000000
.Lneg_half_d: .quad 0xbfe0000000000000
.Lds11:       .quad 0xbe5ae64567f544e4
.Lds9:        .quad 0x3ec71de3a556c734
.Lds7:        .quad 0xbf2a01a01a01a01a
.Lds5:        .quad 0x3f81111111111111
.Lds3:        .quad 0xbfc5555555555555
.Ldc12:       .quad 0x3e21eed8eff8d898
.Ldc10:       .quad 0xbe927e4fb7789f5c
.Ldc8:        .quad 0x3efa01a01a01a01a
.Ldc6:        .quad 0xbf56c16c16c16c17
.Ldc4:        .quad 0x3fa5555555555555
.p2align 3
.Ltwo_over_pi:
    .quad 0x0000000000000000
    .quad 0xa2f9836e4e441529, 0xfc2757d1f534ddc0, 0xdb6295993c439041
    .quad 0xfe5163abdebbc561, 0xb7246e3a424dd2e0, 0x06492eea09d1921c

.section .note.GNU-stack,"",@progbits
