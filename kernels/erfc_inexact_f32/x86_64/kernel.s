.intel_syntax noprefix
# void erfc_inexact_f32(const float *x, float *out, size_t n);
#
# rdi = x, rsi = out, rdx = n. out[i] = erfc(x[i]) within 2 ULP of scipy.special.erfc.
#
# Clean-room table-free AVX2+FMA implementation:
#   - |x| < 0.5f: pure float32 FastTwoSum(1, -x*C0_HI) - fma(x, C0_LO, x^3*P4(x^2))
#   - 0.5f <= |x| < 10.0541954f: 4-lane float64 erfcx [4/5] * deg-8 exp(-x^2)
#     (exact x^2, always normal 2^k, mirrors 2 - r for x < 0, narrows to float32)
#   - Mixed/special vectors route through .Lscalar (integer NaN quieting, zero flags).

.text
.globl erfc_inexact_f32
.type erfc_inexact_f32, @function
.p2align 4
erfc_inexact_f32:
    vbroadcastss ymm15, [rip + .Labs_mask_s]
    vbroadcastsd ymm14, [rip + .Lsign_bit_d]
    vbroadcastsd ymm13, [rip + .Lone_d]
    vbroadcastsd ymm12, [rip + .Ltwo_d]

    cmp     rdx, 4
    jb      .Ltail

.p2align 4
.Lvec4:
    vmovups  xmm0, [rdi]                    # 4 float32 inputs
    vandps   xmm1, xmm0, xmm15              # |x|

    # Fast path 1: all 4 lanes |x| < 0.5f.
    vbroadcastss xmm2, [rip + .Lhalf_s]
    vpcmpgtd xmm3, xmm2, xmm1
    vmovmskps eax, xmm3
    cmp      eax, 15
    je       .Lvec4_small

    # Fast path 2: all 4 lanes 0.5f <= |x| < 10.0541954f.
    vbroadcastss xmm2, [rip + .Lhalf_m1_s]
    vbroadcastss xmm3, [rip + .Lzero_m1_s]
    vpcmpgtd xmm4, xmm1, xmm2
    vpcmpgtd xmm5, xmm1, xmm3
    vandnps  xmm4, xmm5, xmm4
    vmovmskps eax, xmm4
    cmp      eax, 15
    je       .Lvec4_tail_f64

    mov      r8d, 4
.Lvec4_slow_loop:
    vmovss   xmm0, [rdi]
    lea      r10, [rip + .Lvec4_slow_ret]
    jmp      .Lscalar
.Lvec4_slow_ret:
    vmovss   [rsi], xmm0
    add      rdi, 4
    add      rsi, 4
    dec      r8d
    jnz      .Lvec4_slow_loop
    sub      rdx, 4
    cmp      rdx, 4
    jae      .Lvec4
    jmp      .Ltail

.Lvec4_small:
    vmulps   xmm2, xmm0, xmm0
    vbroadcastss xmm6, [rip + .Ls4]
    vfmadd213ps xmm6, xmm2, [rip + .Ls3_v]
    vfmadd213ps xmm6, xmm2, [rip + .Ls2_v]
    vfmadd213ps xmm6, xmm2, [rip + .Ls1_v]
    vfmadd213ps xmm6, xmm2, [rip + .Ls0_v]
    vmulps   xmm2, xmm0, xmm2               # x^3
    vmulps   xmm3, xmm0, [rip + .Lc0_hi_v]
    vxorps   xmm3, xmm3, [rip + .Lsign_bit_s_v]
    vmovaps  xmm7, [rip + .Lone_s_v]
    vaddps   xmm4, xmm7, xmm3               # sh
    vsubps   xmm5, xmm7, xmm4               # 1 - sh
    vaddps   xmm3, xmm5, xmm3               # sl
    vmulps   xmm0, xmm0, [rip + .Lc0_lo_v]
    vfmadd231ps xmm0, xmm2, xmm6
    vsubps   xmm3, xmm3, xmm0
    vaddps   xmm0, xmm4, xmm3
    vmovups  [rsi], xmm0
    add      rdi, 16
    add      rsi, 16
    sub      rdx, 4
    cmp      rdx, 4
    jae      .Lvec4
    jmp      .Ltail

.Lvec4_tail_f64:
    vcvtps2pd ymm0, xmm0                    # 4 doubles
    vandpd    ymm1, ymm0, ymm14             # sign (double)
    vandpd    ymm2, ymm0, [rip + .Labs_mask_d_v] # a = |x|

    vbroadcastsd ymm8, [rip + .Lp4_d]
    vbroadcastsd ymm9, [rip + .Lq5_d]
    vfmadd213pd  ymm8, ymm2, [rip + .Lp3_dv]
    vfmadd213pd  ymm9, ymm2, [rip + .Lq4_dv]
    vfmadd213pd  ymm8, ymm2, [rip + .Lp2_dv]
    vfmadd213pd  ymm9, ymm2, [rip + .Lq3_dv]
    vfmadd213pd  ymm8, ymm2, [rip + .Lp1_dv]
    vfmadd213pd  ymm9, ymm2, [rip + .Lq2_dv]
    vfmadd213pd  ymm8, ymm2, [rip + .Lp0_dv]
    vfmadd213pd  ymm9, ymm2, [rip + .Lq1_dv]
    vfmadd213pd  ymm9, ymm2, ymm13
    vdivpd       ymm11, ymm8, ymm9          # erfcx(a)

    vmulpd       ymm2, ymm2, ymm2
    vxorpd       ymm2, ymm2, ymm14          # z = -a^2
    vbroadcastsd ymm10, [rip + .Lmagic_bias_d]
    vmovapd      ymm8, ymm10
    vfmadd231pd  ymm8, ymm2, [rip + .Linv_ln2_dv]
    vsubpd       ymm10, ymm8, ymm10
    vpsllq       ymm8, ymm8, 52
    vfnmadd231pd ymm2, ymm10, [rip + .Lln2_hi_dv]
    vfnmadd231pd ymm2, ymm10, [rip + .Lln2_lo_dv]
    vbroadcastsd ymm9, [rip + .Ldc8]
    vfmadd213pd  ymm9, ymm2, [rip + .Ldc7_v]
    vfmadd213pd  ymm9, ymm2, [rip + .Ldc6_v]
    vfmadd213pd  ymm9, ymm2, [rip + .Ldc5_v]
    vfmadd213pd  ymm9, ymm2, [rip + .Ldc4_v]
    vfmadd213pd  ymm9, ymm2, [rip + .Ldc3_v]
    vfmadd213pd  ymm9, ymm2, [rip + .Ldc2_v]
    vmulpd       ymm10, ymm2, ymm2
    vfmadd231pd  ymm2, ymm9, ymm10
    vaddpd       ymm2, ymm2, ymm13
    vmulpd       ymm2, ymm2, ymm8           # exp(-a^2)
    vmulpd       ymm2, ymm2, ymm11          # r
    vsubpd       ymm3, ymm12, ymm2          # 2 - r
    vblendvpd    ymm2, ymm2, ymm3, ymm1
    vcvtpd2ps    xmm0, ymm2
    vmovups  [rsi], xmm0
    add      rdi, 16
    add      rsi, 16
    sub      rdx, 4
    cmp      rdx, 4
    jae      .Lvec4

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

# ---------------------------------------------------------------------------
# Scalar fallback: xmm0 = x -> xmm0 = erfc(x), returns via jmp r10.
# Preserves rdi, rsi, rdx, r8, ymm12..ymm15.
# ---------------------------------------------------------------------------
.Lscalar:
    vmovd   eax, xmm0
    mov     r9d, eax
    and     r9d, 0x7fffffff
    cmp     r9d, 0x7f800000
    ja      .Lsc_nan
    cmp     r9d, 0x3f000000             # 0.5f
    jb      .Lsc_small
    test    eax, eax
    js      .Lsc_neg
    cmp     r9d, 0x4120ddfc             # 10.0541954f
    jae     .Lsc_zero
    xor     ecx, ecx
    jmp     .Lsc_tail_f64

.Lsc_neg:
    cmp     r9d, 0x407547cb             # | -3.8325069f |
    jae     .Lsc_two
    mov     ecx, 1

.Lsc_tail_f64:
    vmovd   xmm2, r9d                   # a = |x|
    vcvtss2sd xmm2, xmm2, xmm2
    vmovsd  xmm8, [rip + .Lp4_d]
    vmovsd  xmm9, [rip + .Lq5_d]
    vfmadd213sd xmm8, xmm2, [rip + .Lp3_dv]
    vfmadd213sd xmm9, xmm2, [rip + .Lq4_dv]
    vfmadd213sd xmm8, xmm2, [rip + .Lp2_dv]
    vfmadd213sd xmm9, xmm2, [rip + .Lq3_dv]
    vfmadd213sd xmm8, xmm2, [rip + .Lp1_dv]
    vfmadd213sd xmm9, xmm2, [rip + .Lq2_dv]
    vfmadd213sd xmm8, xmm2, [rip + .Lp0_dv]
    vfmadd213sd xmm9, xmm2, [rip + .Lq1_dv]
    vfmadd213sd xmm9, xmm2, xmm13
    vdivsd  xmm11, xmm8, xmm9
    vmulsd  xmm2, xmm2, xmm2
    vxorpd  xmm2, xmm2, xmm14           # z = -a^2
    vmovsd  xmm10, [rip + .Lmagic_bias_d]
    vmovapd xmm8, xmm10
    vfmadd231sd xmm8, xmm2, [rip + .Linv_ln2_dv]
    vsubsd  xmm10, xmm8, xmm10
    vpsllq  xmm8, xmm8, 52
    vfnmadd231sd xmm2, xmm10, [rip + .Lln2_hi_dv]
    vfnmadd231sd xmm2, xmm10, [rip + .Lln2_lo_dv]
    vmovsd  xmm9, [rip + .Ldc8]
    vfmadd213sd xmm9, xmm2, [rip + .Ldc7_v]
    vfmadd213sd xmm9, xmm2, [rip + .Ldc6_v]
    vfmadd213sd xmm9, xmm2, [rip + .Ldc5_v]
    vfmadd213sd xmm9, xmm2, [rip + .Ldc4_v]
    vfmadd213sd xmm9, xmm2, [rip + .Ldc3_v]
    vfmadd213sd xmm9, xmm2, [rip + .Ldc2_v]
    vmulsd  xmm10, xmm2, xmm2
    vfmadd231sd xmm2, xmm9, xmm10
    vaddsd  xmm2, xmm2, xmm13
    vmulsd  xmm2, xmm2, xmm8
    vmulsd  xmm2, xmm2, xmm11
    test    ecx, ecx
    jz      .Lsc_narrow
    vsubsd  xmm2, xmm12, xmm2
.Lsc_narrow:
    vcvtsd2ss xmm0, xmm0, xmm2
    jmp     r10

.Lsc_small:
    vmulss  xmm2, xmm0, xmm0
    vmovss  xmm6, [rip + .Ls4]
    vfmadd213ss xmm6, xmm2, [rip + .Ls3_v]
    vfmadd213ss xmm6, xmm2, [rip + .Ls2_v]
    vfmadd213ss xmm6, xmm2, [rip + .Ls1_v]
    vfmadd213ss xmm6, xmm2, [rip + .Ls0_v]
    vmulss  xmm2, xmm0, xmm2
    vmulss  xmm3, xmm0, [rip + .Lc0_hi_v]
    vxorps  xmm3, xmm3, [rip + .Lsign_bit_s_v]
    vmovss  xmm7, [rip + .Lone_s_v]
    vaddss  xmm4, xmm7, xmm3
    vsubss  xmm5, xmm7, xmm4
    vaddss  xmm3, xmm5, xmm3
    vmulss  xmm0, xmm0, [rip + .Lc0_lo_v]
    vfmadd231ss xmm0, xmm2, xmm6
    vsubss  xmm3, xmm3, xmm0
    vaddss  xmm0, xmm4, xmm3
    jmp     r10

.Lsc_two:
    vmovss  xmm0, [rip + .Ltwo_s]
    jmp     r10
.Lsc_zero:
    vxorps  xmm0, xmm0, xmm0
    jmp     r10
.Lsc_nan:
    or      eax, 0x00400000
    vmovd   xmm0, eax
    jmp     r10

.section .rodata
.p2align 5
.Labs_mask_d_v: .quad 0x7fffffffffffffff,0x7fffffffffffffff,0x7fffffffffffffff,0x7fffffffffffffff
.Lp0_dv:        .quad 0x3ff0000b9065871e,0x3ff0000b9065871e,0x3ff0000b9065871e,0x3ff0000b9065871e
.Lp1_dv:        .quad 0x3ff51941f36d2e50,0x3ff51941f36d2e50,0x3ff51941f36d2e50,0x3ff51941f36d2e50
.Lp2_dv:        .quad 0x3fea5a2310b956e7,0x3fea5a2310b956e7,0x3fea5a2310b956e7,0x3fea5a2310b956e7
.Lp3_dv:        .quad 0x3fd1ae3ad8cf09ed,0x3fd1ae3ad8cf09ed,0x3fd1ae3ad8cf09ed,0x3fd1ae3ad8cf09ed
.Lq1_dv:        .quad 0x400393c49b0962a7,0x400393c49b0962a7,0x400393c49b0962a7,0x400393c49b0962a7
.Lq2_dv:        .quad 0x4004acbe634869ed,0x4004acbe634869ed,0x4004acbe634869ed,0x4004acbe634869ed
.Lq3_dv:        .quad 0x3ff7faee42b06fd3,0x3ff7faee42b06fd3,0x3ff7faee42b06fd3,0x3ff7faee42b06fd3
.Lq4_dv:        .quad 0x3fdf56b77192d76b,0x3fdf56b77192d76b,0x3fdf56b77192d76b,0x3fdf56b77192d76b
.Linv_ln2_dv:   .quad 0x3ff71547652b82fe,0x3ff71547652b82fe,0x3ff71547652b82fe,0x3ff71547652b82fe
.Lln2_hi_dv:    .quad 0x3fe62e42fefa39ef,0x3fe62e42fefa39ef,0x3fe62e42fefa39ef,0x3fe62e42fefa39ef
.Lln2_lo_dv:    .quad 0x3c7abc9e3b39803f,0x3c7abc9e3b39803f,0x3c7abc9e3b39803f,0x3c7abc9e3b39803f
.Ldc2_v:        .quad 0x3fe0000000000000,0x3fe0000000000000,0x3fe0000000000000,0x3fe0000000000000
.Ldc3_v:        .quad 0x3fc5555555555555,0x3fc5555555555555,0x3fc5555555555555,0x3fc5555555555555
.Ldc4_v:        .quad 0x3fa5555555555555,0x3fa5555555555555,0x3fa5555555555555,0x3fa5555555555555
.Ldc5_v:        .quad 0x3f81111111111111,0x3f81111111111111,0x3f81111111111111,0x3f81111111111111
.Ldc6_v:        .quad 0x3f56c16c16c16c17,0x3f56c16c16c16c17,0x3f56c16c16c16c17,0x3f56c16c16c16c17
.Ldc7_v:        .quad 0x3f2a01a01a01a01a,0x3f2a01a01a01a01a,0x3f2a01a01a01a01a,0x3f2a01a01a01a01a
.p2align 4
.Lsign_bit_s_v: .long 0x80000000,0x80000000,0x80000000,0x80000000
.Lone_s_v:      .long 0x3f800000,0x3f800000,0x3f800000,0x3f800000
.Lc0_hi_v:      .long 0x3f906ebb,0x3f906ebb,0x3f906ebb,0x3f906ebb
.Lc0_lo_v:      .long 0xb37bd649,0xb37bd649,0xb37bd649,0xb37bd649
.Ls0_v:         .long 0xbec093a3,0xbec093a3,0xbec093a3,0xbec093a3
.Ls1_v:         .long 0x3de7178b,0x3de7178b,0x3de7178b,0x3de7178b
.Ls2_v:         .long 0xbcdc1393,0xbcdc1393,0xbcdc1393,0xbcdc1393
.Ls3_v:         .long 0x3baaac71,0x3baaac71,0x3baaac71,0x3baaac71
.p2align 3
.Lsign_bit_d:   .quad 0x8000000000000000
.Lone_d:        .quad 0x3ff0000000000000
.Ltwo_d:        .quad 0x4000000000000000
.Lmagic_bias_d: .quad 0x43380000000003ff
.Lp4_d:         .quad 0x3fa6bba927426c8f
.Lq5_d:         .quad 0x3fb42585d9cdda07
.Ldc8:          .quad 0x3efa01a01a01a01a
.p2align 2
.Labs_mask_s:   .long 0x7fffffff
.Lhalf_s:       .long 0x3f000000
.Lhalf_m1_s:    .long 0x3effffff
.Lzero_m1_s:    .long 0x4120ddfb
.Ltwo_s:        .long 0x40000000
.Ls4:           .long 0xba4d4ba4

.section .note.GNU-stack,"",@progbits
