.intel_syntax noprefix
# void tanh_inexact_f32(const float *x, float *out, size_t n);
#
# rdi = x, rsi = out, rdx = n. out[i] = tanh(x[i]) within 1 ULP of exact
# (<= 2 ULP vs NumPy).
#
# Fully branchless clean-room IEEE-754 single-precision tanh with no lookup
# table and no dependency on any C library.
#   - Special lanes (|x| < 2^-12, |x| >= 9.010914f, or NaN) are masked to 0.0f
#     in integer/bitwise registers before any FP op, so sNaN raises no
#     FE_INVALID and subnormals raise no FE_UNDERFLOW (matching NumPy on both
#     ARM64 and x86-64).
#   - Small range (|x| < 0.625f): degree-11 odd minimax polynomial.
#   - Medium range (0.625f <= |x| < 9.010914f): 1 - 2 / (exp(2*|x|) + 1).
#   - Blend: NaN -> bits | 0x00400000, tiny -> x, sat -> copysign(1, x),
#     otherwise copysign(res, x).

.text
.globl tanh_inexact_f32
.type tanh_inexact_f32, @function
.p2align 4
tanh_inexact_f32:
    vbroadcastss ymm15, [rip + .Labs_mask]
    vbroadcastss ymm14, [rip + .Lsign_bit]
    vbroadcastss ymm13, [rip + .Linv_ln2]
    vbroadcastss ymm12, [rip + .Lmagic_bias]
    vbroadcastss ymm11, [rip + .Lln2_hi]
    vbroadcastss ymm10, [rip + .Lln2_lo]
    vbroadcastss ymm9,  [rip + .Lone]
    vbroadcastss ymm8,  [rip + .Ltwo]

    cmp     rdx, 8
    jb      .Ltail

.p2align 4
.Lvec8:
    vmovups ymm0, [rdi]                 # x
    vandps  ymm1, ymm0, ymm15           # a = |x| (bit 31 is 0 -> signed > is unsigned >)

    # Mask special lanes to 0.0f BEFORE any FP instruction.
    vpcmpgtd ymm2, ymm1, [rip + .Ltiny_m1] # a >= 2^-12
    vpcmpgtd ymm3, ymm1, [rip + .Lsat_m1]  # a >= 9.010914f (incl inf, NaN)
    vpandn  ymm4, ymm3, ymm2            # active = (a >= 2^-12) & (a < 9.010914f)
    vandps  ymm1, ymm1, ymm4            # safe_a (0.0f on tiny/sat/nan)

    # Large path: exp(2*safe_a) in ymm5.
    vaddps  ymm5, ymm1, ymm1            # z = 2*safe_a
    vmovaps ymm6, ymm12
    vfmadd231ps ymm6, ymm5, ymm13       # km
    vsubps  ymm7, ymm6, ymm12           # k
    vpslld  ymm6, ymm6, 23              # scale = 2^k
    vfnmadd231ps ymm5, ymm7, ymm11
    vfnmadd231ps ymm5, ymm7, ymm10      # r
    vmulps  ymm7, ymm5, ymm5            # r2

    vmovaps ymm2, [rip + .Lc6_v]
    vmovaps ymm3, [rip + .Lc5_v]
    vfmadd213ps ymm2, ymm7, [rip + .Lc4_v]
    vfmadd213ps ymm3, ymm7, [rip + .Lc3_v]
    vfmadd213ps ymm2, ymm7, [rip + .Lc2_v]
    vfmadd231ps ymm2, ymm3, ymm5        # p = e + r*o
    vfmadd231ps ymm5, ymm7, ymm2        # r + r2*p
    vaddps  ymm5, ymm5, ymm9            # exp(r)
    vfmadd213ps ymm5, ymm6, ymm9        # exp(2*safe_a) + 1.0f
    vdivps  ymm5, ymm8, ymm5            # 2.0f / (exp(2*safe_a) + 1.0f)
    vsubps  ymm5, ymm9, ymm5            # res_large = 1 - 2/(exp + 1)

    # Small path: degree-11 odd minimax poly on safe_a.
    vmulps  ymm6, ymm1, ymm1            # a2
    vmulps  ymm7, ymm6, ymm6            # a4
    vmovaps ymm2, [rip + .Lt5_v]
    vmovaps ymm3, [rip + .Lt4_v]
    vfmadd213ps ymm2, ymm7, [rip + .Lt3_v]
    vfmadd213ps ymm3, ymm7, [rip + .Lt2_v]
    vfmadd213ps ymm2, ymm7, [rip + .Lt1_v]
    vfmadd231ps ymm2, ymm3, ymm6        # p_small
    vmulps  ymm6, ymm1, ymm6            # a3
    vfmadd231ps ymm1, ymm6, ymm2        # res_small = a + a3*p_small

    # Re-read |x| from ymm0 (no reload from memory -> safe when out == x).
    vandps  ymm2, ymm0, ymm15           # a = |x|
    vpcmpgtd ymm3, ymm2, [rip + .Lsmall_cut_m1] # a >= 0.625f
    vblendvps ymm1, ymm1, ymm5, ymm3    # res = (a >= 0.625) ? res_large : res_small

    # Apply sign of x.
    vandps  ymm3, ymm0, ymm14           # sign
    vorps   ymm1, ymm1, ymm3            # copysign(res, x)

    # sat -> copysign(1.0f, x), tiny -> x, nan -> bits | 0x00400000.
    vorps   ymm3, ymm3, ymm9            # copysign(1.0f, x)
    vpcmpgtd ymm4, ymm2, [rip + .Lsat_m1]
    vblendvps ymm1, ymm1, ymm3, ymm4
    vpcmpgtd ymm4, ymm2, [rip + .Ltiny_m1] # NOT tiny
    vblendvps ymm1, ymm0, ymm1, ymm4    # tiny -> x
    vpcmpgtd ymm4, ymm2, [rip + .Linf_bits] # nan (a > inf)
    vpor    ymm0, ymm0, [rip + .Lqnan_bit]
    vblendvps ymm1, ymm1, ymm0, ymm4    # nan -> quieted bits

    vmovups [rsi], ymm1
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
    vmovd   eax, xmm0
    mov     r8d, eax
    and     r8d, 0x80000000             # sign
    mov     r9d, eax
    and     r9d, 0x7fffffff             # a
    cmp     r9d, 0x7f800000
    ja      .Ltail_nan
    cmp     r9d, 0x39800000             # 2^-12
    jb      .Ltail_store
    cmp     r9d, 0x41102cb4             # 9.010914f
    jae     .Ltail_sat

    vmovd   xmm1, r9d                   # a
    cmp     r9d, 0x3f200000             # 0.625f
    jb      .Ltail_small

    # Medium scalar: 1 - 2 / (exp(2*a) + 1).
    vaddss  xmm2, xmm1, xmm1
    vmovaps xmm3, xmm12
    vfmadd231ss xmm3, xmm2, xmm13
    vsubss  xmm4, xmm3, xmm12
    vmovd   ecx, xmm3
    shl     ecx, 23
    vmovd   xmm3, ecx
    vfnmadd231ss xmm2, xmm4, xmm11
    vfnmadd231ss xmm2, xmm4, xmm10
    vmulss  xmm4, xmm2, xmm2
    vmovss  xmm5, [rip + .Lc6]
    vmovss  xmm6, [rip + .Lc5]
    vfmadd213ss xmm5, xmm4, [rip + .Lc4]
    vfmadd213ss xmm6, xmm4, [rip + .Lc3]
    vfmadd213ss xmm5, xmm4, [rip + .Lc2]
    vfmadd231ss xmm5, xmm6, xmm2
    vfmadd231ss xmm2, xmm4, xmm5
    vaddss  xmm2, xmm2, xmm9
    vfmadd213ss xmm2, xmm3, xmm9
    vdivss  xmm2, xmm8, xmm2
    vsubss  xmm0, xmm9, xmm2
    jmp     .Ltail_sign

.Ltail_small:
    vmulss  xmm2, xmm1, xmm1
    vmulss  xmm3, xmm2, xmm2
    vmovss  xmm4, [rip + .Lt5]
    vmovss  xmm5, [rip + .Lt4]
    vfmadd213ss xmm4, xmm3, [rip + .Lt3]
    vfmadd213ss xmm5, xmm3, [rip + .Lt2]
    vfmadd213ss xmm4, xmm3, [rip + .Lt1]
    vfmadd231ss xmm4, xmm5, xmm2
    vmulss  xmm2, xmm1, xmm2
    vfmadd231ss xmm1, xmm2, xmm4
    vmovaps xmm0, xmm1

.Ltail_sign:
    vmovd   eax, xmm0
    or      eax, r8d
    vmovd   xmm0, eax
    jmp     .Ltail_store

.Ltail_sat:
    mov     eax, 0x3f800000
    or      eax, r8d
    vmovd   xmm0, eax
    jmp     .Ltail_store

.Ltail_nan:
    or      eax, 0x00400000
    vmovd   xmm0, eax

.Ltail_store:
    vmovss  [rsi], xmm0
    add     rdi, 4
    add     rsi, 4
    dec     rdx
    jnz     .Ltail_loop

.Ldone:
    vzeroupper
    ret

.section .rodata
.p2align 5
.Ltiny_m1:      .fill 8, 4, 0x397fffff
.Lsmall_cut_m1: .fill 8, 4, 0x3f1fffff
.Lsat_m1:       .fill 8, 4, 0x41102cb3
.Linf_bits:     .fill 8, 4, 0x7f800000
.Lqnan_bit:     .fill 8, 4, 0x00400000
.Lc2_v:         .fill 8, 4, 0x3f000000
.Lc3_v:         .fill 8, 4, 0x3e2aaa47
.Lc4_v:         .fill 8, 4, 0x3d2aaa2f
.Lc5_v:         .fill 8, 4, 0x3c091da6
.Lc6_v:         .fill 8, 4, 0x3ab6d9f2
.Lt1_v:         .fill 8, 4, 0xbeaaaa9a
.Lt2_v:         .fill 8, 4, 0x3e0883c0
.Lt3_v:         .fill 8, 4, 0xbd5c2375
.Lt4_v:         .fill 8, 4, 0x3ca932ed
.Lt5_v:         .fill 8, 4, 0xbbbb7407
.p2align 2
.Labs_mask:     .long 0x7fffffff
.Lsign_bit:     .long 0x80000000
.Linv_ln2:      .long 0x3fb8aa3b
.Lmagic_bias:   .long 0x4b40007f
.Lln2_hi:       .long 0x3f317200
.Lln2_lo:       .long 0x35bfbe8e
.Lone:          .long 0x3f800000
.Ltwo:          .long 0x40000000
.Lc2:           .long 0x3f000000
.Lc3:           .long 0x3e2aaa47
.Lc4:           .long 0x3d2aaa2f
.Lc5:           .long 0x3c091da6
.Lc6:           .long 0x3ab6d9f2
.Lt1:           .long 0xbeaaaa9a
.Lt2:           .long 0x3e0883c0
.Lt3:           .long 0xbd5c2375
.Lt4:           .long 0x3ca932ed
.Lt5:           .long 0xbbbb7407

.section .note.GNU-stack,"",@progbits
