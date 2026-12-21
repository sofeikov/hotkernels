.intel_syntax noprefix
# void expit_inexact_f32(const float *x, float *out, size_t n);
#
# rdi = x, rsi = out, rdx = n. out[i] = 1 / (1 + exp(-x[i])) within 3 ULP.
#
# Clean-room IEEE-754 single-precision logistic sigmoid with no lookup table and
# no dependency on any C library or scipy. Reuses exp_inexact_f32's Cody-Waite
# reduction and degree-6 minimax polynomial.
# Main loop processes 16 elements (two 8-lane AVX2 vectors), loading both inputs
# before storing so out may alias x safely.

.text
.globl expit_inexact_f32
.type expit_inexact_f32, @function
.p2align 4
expit_inexact_f32:
    vbroadcastss ymm15, [rip + .Labs_mask]
    vbroadcastss ymm14, [rip + .Lfast_max]
    vbroadcastss ymm13, [rip + .Linv_ln2]
    vbroadcastss ymm12, [rip + .Lmagic_bias]
    vbroadcastss ymm11, [rip + .Lln2_hi]
    vbroadcastss ymm10, [rip + .Lln2_lo]
    vbroadcastss ymm9,  [rip + .Lone]

    cmp     rdx, 16
    jb      .Lvec8

.p2align 4
.Lvec16:
    vmovups ymm0, [rdi]                 # xA
    vmovups ymm1, [rdi + 32]            # xB

    vandps  ymm2, ymm0, ymm15           # |xA|
    vandps  ymm3, ymm1, ymm15           # |xB|
    vpcmpgtd ymm4, ymm2, ymm14          # |xA| > 87.0f
    vpcmpgtd ymm5, ymm3, ymm14          # |xB| > 87.0f
    vpor    ymm4, ymm4, ymm5
    vptest  ymm4, ymm4
    jnz     .Lvec16_slow

    vbroadcastss ymm15, [rip + .Lsign_bit]
    vxorps  ymm0, ymm0, ymm15           # zA = -xA
    vxorps  ymm1, ymm1, ymm15           # zB = -xB

    vmovaps ymm2, ymm12
    vmovaps ymm3, ymm12
    vfmadd231ps ymm2, ymm0, ymm13
    vfmadd231ps ymm3, ymm1, ymm13
    vsubps  ymm4, ymm2, ymm12
    vsubps  ymm5, ymm3, ymm12
    vpslld  ymm2, ymm2, 23
    vpslld  ymm3, ymm3, 23

    vfnmadd231ps ymm0, ymm4, ymm11
    vfnmadd231ps ymm1, ymm5, ymm11
    vfnmadd231ps ymm0, ymm4, ymm10
    vfnmadd231ps ymm1, ymm5, ymm10

    vmulps  ymm4, ymm0, ymm0
    vmulps  ymm5, ymm1, ymm1

    vbroadcastss ymm6, [rip + .Lc6]
    vbroadcastss ymm8, [rip + .Lc5]
    vmovaps ymm7, ymm6
    vmulps  ymm6, ymm6, ymm4
    vmulps  ymm7, ymm7, ymm5
    vaddps  ymm6, ymm6, [rip + .Lc4_v]
    vaddps  ymm7, ymm7, [rip + .Lc4_v]

    vfmadd213ps ymm6, ymm4, [rip + .Lc2_v]
    vfmadd213ps ymm7, ymm5, [rip + .Lc2_v]

    vmovaps ymm15, ymm8
    vfmadd213ps ymm8, ymm4, [rip + .Lc3_v]
    vfmadd213ps ymm15, ymm5, [rip + .Lc3_v]

    vfmadd231ps ymm6, ymm8, ymm0
    vfmadd231ps ymm7, ymm15, ymm1

    vfmadd231ps ymm0, ymm4, ymm6
    vfmadd231ps ymm1, ymm5, ymm7
    vaddps  ymm0, ymm0, ymm9
    vaddps  ymm1, ymm1, ymm9
    vmulps  ymm0, ymm0, ymm2            # exp(-xA)
    vmulps  ymm1, ymm1, ymm3            # exp(-xB)
    vaddps  ymm0, ymm0, ymm9
    vaddps  ymm1, ymm1, ymm9
    vdivps  ymm0, ymm9, ymm0
    vdivps  ymm1, ymm9, ymm1

    vbroadcastss ymm15, [rip + .Labs_mask]
    vmovups [rsi], ymm0
    vmovups [rsi + 32], ymm1
    add     rdi, 64
    add     rsi, 64
    sub     rdx, 16
    cmp     rdx, 16
    jae     .Lvec16

.Lvec8:
    cmp     rdx, 8
    jb      .Ltail

    vmovups ymm0, [rdi]
    vandps  ymm2, ymm0, ymm15
    vpcmpgtd ymm4, ymm2, ymm14
    vptest  ymm4, ymm4
    jnz     .Ltail

    vxorps  ymm0, ymm0, [rip + .Lsign_bit_v]
    vmovaps ymm2, ymm12
    vfmadd231ps ymm2, ymm0, ymm13
    vsubps  ymm4, ymm2, ymm12
    vpslld  ymm2, ymm2, 23
    vfnmadd231ps ymm0, ymm4, ymm11
    vfnmadd231ps ymm0, ymm4, ymm10
    vmulps  ymm4, ymm0, ymm0
    vbroadcastss ymm6, [rip + .Lc6]
    vbroadcastss ymm8, [rip + .Lc5]
    vfmadd213ps ymm6, ymm4, [rip + .Lc4_v]
    vfmadd213ps ymm6, ymm4, [rip + .Lc2_v]
    vfmadd213ps ymm8, ymm4, [rip + .Lc3_v]
    vfmadd231ps ymm6, ymm8, ymm0
    vfmadd231ps ymm0, ymm4, ymm6
    vaddps  ymm0, ymm0, ymm9
    vmulps  ymm0, ymm0, ymm2
    vaddps  ymm0, ymm0, ymm9
    vdivps  ymm0, ymm9, ymm0
    vmovups [rsi], ymm0
    add     rdi, 32
    add     rsi, 32
    sub     rdx, 8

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

.Lvec16_slow:
    mov     rcx, 16
.Lvec16_sl:
    vmovss  xmm0, [rdi]
    lea     r10, [rip + .Lvec16_sr]
    jmp     .Lscalar
.Lvec16_sr:
    vmovss  [rsi], xmm0
    add     rdi, 4
    add     rsi, 4
    dec     rcx
    jnz     .Lvec16_sl
    sub     rdx, 16
    cmp     rdx, 16
    jae     .Lvec16
    jmp     .Lvec8

# ---------------------------------------------------------------------------
# Scalar fallback: xmm0 = x -> xmm0 = expit(x), returns via jmp r10.
# Preserves rdi, rsi, rdx, rcx, ymm9..ymm15.
# ---------------------------------------------------------------------------
.Lscalar:
    vmovd   eax, xmm0
    mov     r8d, eax
    and     r8d, 0x7fffffff
    cmp     r8d, 0x7f800000
    ja      .Lsc_nan
    je      .Lsc_inf
    cmp     r8d, 0x42ae0000             # 87.0f
    ja      .Lsc_edge

    vxorps  xmm0, xmm0, [rip + .Lsign_bit]
    vmovaps xmm1, xmm12
    vfmadd231ss xmm1, xmm0, xmm13
    vsubss  xmm2, xmm1, xmm12
    vmovd   r9d, xmm1
    shl     r9d, 23
    vmovd   xmm1, r9d
    vfnmadd231ss xmm0, xmm2, xmm11
    vfnmadd231ss xmm0, xmm2, xmm10
    vmulss  xmm2, xmm0, xmm0
    vmovss  xmm3, [rip + .Lc6]
    vmovss  xmm4, [rip + .Lc5]
    vfmadd213ss xmm3, xmm2, [rip + .Lc4]
    vfmadd213ss xmm3, xmm2, [rip + .Lc2]
    vfmadd213ss xmm4, xmm2, [rip + .Lc3]
    vfmadd231ss xmm3, xmm4, xmm0
    vfmadd231ss xmm0, xmm2, xmm3
    vaddss  xmm0, xmm0, xmm9
    vmulss  xmm0, xmm0, xmm1
    vaddss  xmm0, xmm0, xmm9
    vdivss  xmm0, xmm9, xmm0
    jmp     r10

.Lsc_inf:
    test    eax, eax
    js      .Lsc_zero
.Lsc_one:
    vmovss  xmm0, [rip + .Lone]
    jmp     r10
.Lsc_zero:
    vxorps  xmm0, xmm0, xmm0
    jmp     r10
.Lsc_nan:
    or      eax, 0x00400000
    vmovd   xmm0, eax
    jmp     r10

.Lsc_edge:
    test    eax, eax
    jns     .Lsc_one
    cmp     r8d, 0x42b17218             # | -88.7228394f |
    jae     .Lsc_zero

    # (-88.7228394f, -87.0f): expit(x) == exp(x) in float64 narrowed to float32.
    vcvtss2sd xmm0, xmm0, xmm0
    vmovsd  xmm1, [rip + .Lmagic_bias_d]
    vfmadd231sd xmm1, xmm0, [rip + .Linv_ln2_d]
    vsubsd  xmm2, xmm1, [rip + .Lmagic_bias_d]
    vmovq   rax, xmm1
    shl     rax, 52
    vmovq   xmm1, rax
    vfnmadd231sd xmm0, xmm2, [rip + .Lln2_hi_d]
    vfnmadd231sd xmm0, xmm2, [rip + .Lln2_lo_d]
    vmovsd  xmm3, [rip + .Ldc8]
    vfmadd213sd xmm3, xmm0, [rip + .Ldc7]
    vfmadd213sd xmm3, xmm0, [rip + .Ldc6]
    vfmadd213sd xmm3, xmm0, [rip + .Ldc5]
    vfmadd213sd xmm3, xmm0, [rip + .Ldc4]
    vfmadd213sd xmm3, xmm0, [rip + .Ldc3]
    vfmadd213sd xmm3, xmm0, [rip + .Ldc2]
    vmulsd  xmm2, xmm0, xmm0
    vfmadd231sd xmm0, xmm3, xmm2
    vaddsd  xmm0, xmm0, [rip + .Lone_d]
    vmulsd  xmm0, xmm0, xmm1
    vcvtsd2ss xmm0, xmm0, xmm0
    jmp     r10

.section .rodata
.p2align 5
.Lsign_bit_v:
    .long 0x80000000, 0x80000000, 0x80000000, 0x80000000
    .long 0x80000000, 0x80000000, 0x80000000, 0x80000000
.Lc2_v:
    .long 0x3f000000, 0x3f000000, 0x3f000000, 0x3f000000
    .long 0x3f000000, 0x3f000000, 0x3f000000, 0x3f000000
.Lc3_v:
    .long 0x3e2aaa47, 0x3e2aaa47, 0x3e2aaa47, 0x3e2aaa47
    .long 0x3e2aaa47, 0x3e2aaa47, 0x3e2aaa47, 0x3e2aaa47
.Lc4_v:
    .long 0x3d2aaa2f, 0x3d2aaa2f, 0x3d2aaa2f, 0x3d2aaa2f
    .long 0x3d2aaa2f, 0x3d2aaa2f, 0x3d2aaa2f, 0x3d2aaa2f
.p2align 2
.Labs_mask:   .long 0x7fffffff
.Lsign_bit:   .long 0x80000000
.Lfast_max:   .long 0x42ae0000
.Linv_ln2:    .long 0x3fb8aa3b
.Lmagic_bias: .long 0x4b40007f
.Lln2_hi:     .long 0x3f317200
.Lln2_lo:     .long 0x35bfbe8e
.Lone:        .long 0x3f800000
.Lc2:         .long 0x3f000000
.Lc3:         .long 0x3e2aaa47
.Lc4:         .long 0x3d2aaa2f
.Lc5:         .long 0x3c091da6
.Lc6:         .long 0x3ab6d9f2
.p2align 3
.Linv_ln2_d:    .quad 0x3ff71547652b82fe
.Lmagic_bias_d: .quad 0x43380000000003ff
.Lln2_hi_d:     .quad 0x3fe62e42fefa39ef
.Lln2_lo_d:     .quad 0x3c7abc9e3b39803f
.Lone_d:        .quad 0x3ff0000000000000
.Ldc8:          .quad 0x3efa01a01a01a01a
.Ldc7:          .quad 0x3f2a01a01a01a01a
.Ldc6:          .quad 0x3f56c16c16c16c17
.Ldc5:          .quad 0x3f81111111111111
.Ldc4:          .quad 0x3fa5555555555555
.Ldc3:          .quad 0x3fc5555555555555
.Ldc2:          .quad 0x3fe0000000000000

.section .note.GNU-stack,"",@progbits
