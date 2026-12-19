.intel_syntax noprefix
# void cos_inexact_f32(const float *x, float *out, size_t n);
#
# rdi = x, rsi = out, rdx = n. out[i] = cos(x[i]) within 1 ULP of exact
# (<= 2 ULP vs NumPy).
#
# Clean-room IEEE-754 single-precision cosine with no dependency on any C
# library.
#   - Fast path (0 <= |x| < 16384.0f): 4-term exact Cody-Waite reduction
#     modulo pi/2 (10+10+10+24 bits) with one Knuth TwoSum and FastTwoSum
#     into (r, rl), then branchless unified degree-4-in-r^2 2-way Horner
#     polynomial selecting sine (s3..s9) or cosine (c4..c10) by (q & 1),
#     FastTwoSum(1.0, -0.5*r^2) for cosine, rl compensation, and quadrant
#     sign XOR.
#   - Slow path: exact 192-bit Payne-Hanek in float64 for |x| >= 16384.0f
#     (up to FLT_MAX), NaN + FE_INVALID for ±inf, quieted NaN for NaN.
#     Subnormals stay on the fast path so r*r raises FE_UNDERFLOW while
#     returning 1.0f, matching NumPy on both ARM64 and x86-64.

.text
.globl cos_inexact_f32
.type cos_inexact_f32, @function
.p2align 4
cos_inexact_f32:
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
    vandps  ymm0, ymm0, ymm15           # ax = |x| (bit 31 is 0 -> unsigned >)
    vpcmpgtd ymm1, ymm0, ymm14          # ax >= 16384.0f (incl inf, NaN)
    vptest  ymm1, ymm1
    jnz     .Lvec8_slow

    # k_magic = fma(ax, INV_PI2, MAGIC); k = k_magic - MAGIC.
    vmovaps ymm1, ymm12
    vfmadd231ps ymm1, ymm0, ymm13       # km
    vsubps  ymm2, ymm1, ymm12           # k

    # pick_sin = (q & 1) ? all1 : 0 in ymm3; neg_mask = ((q+1)&2)<<30 in ymm4.
    vpslld  ymm3, ymm1, 31              # bit 31 = (q & 1)
    vpsrad  ymm3, ymm3, 31              # all-1s iff q & 1
    vpaddd  ymm4, ymm1, [rip + .Lint_one]
    vpslld  ymm4, ymm4, 30
    vandps  ymm4, ymm4, [rip + .Lsign_bit_v] # neg_mask

    # 4-term Cody-Waite (10+10+10+24 bits) with one Knuth TwoSum + FastTwoSum:
    vfnmadd231ps ymm0, ymm2, ymm11      # r1 = ax - k*PI2_1
    vfnmadd231ps ymm0, ymm2, [rip + .Lpi2_2_v] # r2
    vxorps  ymm5, ymm5, ymm5
    vsubps  ymm5, ymm5, ymm2            # -k
    vmulps  ymm6, ymm5, [rip + .Lpi2_3_v] # w = -k*PI2_3
    vaddps  ymm7, ymm0, ymm6            # r3 = r2 + w
    vsubps  ymm8, ymm7, ymm0            # v = r3 - r2
    vsubps  ymm9, ymm7, ymm8            # r3 - v
    vsubps  ymm0, ymm0, ymm9            # r2 - (r3 - v)
    vsubps  ymm6, ymm6, ymm8            # w - v
    vaddps  ymm0, ymm0, ymm6            # e3
    vfnmadd231ps ymm0, ymm2, [rip + .Lpi2_4_v] # r_lo
    vaddps  ymm5, ymm7, ymm0            # r
    vsubps  ymm7, ymm7, ymm5            # r3 - r
    vaddps  ymm0, ymm7, ymm0            # rl

    # Powers: r2 in ymm2, r4 in ymm6, r3 in ymm7.
    vmulps  ymm2, ymm5, ymm5            # r2
    vmulps  ymm6, ymm2, ymm2            # r4
    vmulps  ymm7, ymm5, ymm2            # r3

    # Unified degree-4-in-r2 2-way Horner:
    vmovaps ymm8,  [rip + .Lc10_v]
    vblendvps ymm8,  ymm8,  [rip + .Ls9_v], ymm3
    vmovaps ymm9,  [rip + .Lc6_v]
    vblendvps ymm9,  ymm9,  [rip + .Ls5_v], ymm3
    vfmadd213ps ymm8, ymm6, ymm9        # hi
    vmovaps ymm9,  [rip + .Lc8_v]
    vblendvps ymm9,  ymm9,  [rip + .Ls7_v], ymm3
    vmovaps ymm10, [rip + .Lc4_v]
    vblendvps ymm10, ymm10, [rip + .Ls3_v], ymm3
    vfmadd213ps ymm9, ymm6, ymm10       # lo
    vfmadd213ps ymm8, ymm2, ymm9        # p = hi*r2 + lo

    # Cosine compensated main term: FastTwoSum(1.0f, -0.5f*r2).
    vmulps  ymm2, ymm2, [rip + .Lneg_half_v]
    vmovaps ymm10, [rip + .Lone_v]
    vaddps  ymm9, ymm10, ymm2           # sh
    vsubps  ymm10, ymm10, ymm9
    vaddps  ymm10, ymm10, ymm2          # sl
    vfnmadd231ps ymm10, ymm5, ymm0      # sl - r*rl

    vblendvps ymm2, ymm9, ymm5, ymm3    # base = pick_sin ? r : sh
    vblendvps ymm6, ymm6, ymm7, ymm3    # pow  = pick_sin ? r3 : r4
    vblendvps ymm0, ymm10, ymm0, ymm3   # lo   = pick_sin ? rl : sl-r*rl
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
    vzeroupper
    ret

.Lvec8_slow:
    mov     rcx, 8
.Lvec8_sl:
    vmovss  xmm0, [rdi]
    lea     r10, [rip + .Lvec8_sr]
    jmp     .Lscalar
.Lvec8_sr:
    vmovss  [rsi], xmm0
    add     rdi, 4
    add     rsi, 4
    dec     rcx
    jnz     .Lvec8_sl
    sub     rdx, 8
    cmp     rdx, 8
    jae     .Lvec8
    jmp     .Ltail

# ---------------------------------------------------------------------------
# Scalar fallback: xmm0 = x -> xmm0 = cos(x), returns via jmp r10.
# Preserves rdi, rsi, rdx, rcx, ymm11..ymm15.
# ---------------------------------------------------------------------------
.Lscalar:
    vmovd   eax, xmm0
    and     eax, 0x7fffffff
    cmp     eax, 0x7f800000
    jae     .Lsc_inf_nan
    cmp     eax, 0x46800000             # 16384.0f
    jae     .Lsc_ph

    # Fast scalar path (includes subnormals so r*r raises FE_UNDERFLOW).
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

# Exact 192-bit Payne-Hanek in float64 for |x| >= 16384.0f up to FLT_MAX.
.Lsc_ph:
    mov     [rsp - 8], rdx
    mov     [rsp - 16], rcx
    mov     [rsp - 24], r10
    vmovd   xmm0, eax
    vcvtss2sd xmm0, xmm0, xmm0
    vmovq   rax, xmm0
    mov     rcx, rax
    shr     rcx, 52
    sub     rcx, 1013
    mov     r9, 0x000fffffffffffff
    and     r9, rax
    mov     r8, 0x0010000000000000
    or      r9, r8                      # 53-bit significand

    mov     r10, rcx
    shr     r10, 6                      # word index (0..2)
    and     ecx, 63                     # bit shift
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
    # Multiply r9 * (rax : r11 : rdx).
    mov     r10, rdx                    # save w2
    mov     r8, rax                     # save w0
    mov     rax, r9
    mul     r10                         # rdx:rax = r9 * w2
    mov     r10, rdx                    # carry into low word
    mov     rax, r9
    mul     r11                         # rdx:rax = r9 * w1
    add     rax, r10
    adc     rdx, 0
    mov     r10, rax                    # f1
    mov     r11, rdx                    # carry into high word
    imul    r8, r9                      # low 64 bits of r9 * w0
    add     r8, r11                     # f0

    # q = f0 >> 62; f0 &= (1<<62)-1.
    mov     rax, r8
    shr     rax, 62                     # q
    mov     r11, 0x3fffffffffffffff
    and     r8, r11
    xor     r9d, r9d                    # negate flag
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
    mov     r8d, eax                    # q
    mov     rdx, [rsp - 8]
    mov     rcx, [rsp - 16]
    mov     r10, [rsp - 24]

.Lsc_eval_d:
    vmulsd  xmm1, xmm0, xmm0            # r2
    test    r8d, 1
    jnz     .Lsc_sin_d
    vmovsd  xmm2, [rip + .Ldc12]
    vfmadd213sd xmm2, xmm1, [rip + .Ldc10]
    vfmadd213sd xmm2, xmm1, [rip + .Ldc8]
    vfmadd213sd xmm2, xmm1, [rip + .Ldc6]
    vfmadd213sd xmm2, xmm1, [rip + .Ldc4]
    vfmadd213sd xmm2, xmm1, [rip + .Lneg_half_d]
    vfmadd213sd xmm2, xmm1, [rip + .Lone_d]
    vmovaps xmm0, xmm2
    jmp     .Lsc_qsign
.Lsc_sin_d:
    vmovsd  xmm2, [rip + .Lds11]
    vfmadd213sd xmm2, xmm1, [rip + .Lds9]
    vfmadd213sd xmm2, xmm1, [rip + .Lds7]
    vfmadd213sd xmm2, xmm1, [rip + .Lds5]
    vfmadd213sd xmm2, xmm1, [rip + .Lds3]
    vmulsd  xmm1, xmm1, xmm0
    vfmadd231sd xmm0, xmm2, xmm1
.Lsc_qsign:
    inc     r8d
    test    r8d, 2
    jz      .Lsc_cvt
    vxorpd  xmm0, xmm0, [rip + .Lsign_d]
.Lsc_cvt:
    vcvtsd2ss xmm0, xmm0, xmm0
    jmp     r10

.section .rodata
.p2align 5
.Lint_one:    .fill 8, 4, 1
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
.Linv_pi2:     .long 0x3f22f983
.Lmagic:       .long 0x4b400000
.Lpi2_1:       .long 0x3fc90000
.Lpi2_2:       .long 0x39fd8000
.Lpi2_3:       .long 0x34a88000
.Lpi2_4:       .long 0x2e85a309
.p2align 4
.Lsign_d:     .quad 0x8000000000000000, 0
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
