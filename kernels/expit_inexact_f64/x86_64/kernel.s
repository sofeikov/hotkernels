.intel_syntax noprefix
# void expit_inexact_f64(const double *x, double *out, size_t n);
#
# rdi = x, rsi = out, rdx = n. out[i] = 1 / (1 + exp(-x[i])) within 3 ULP.
#
# Clean-room IEEE-754 double-precision logistic sigmoid with no lookup table and
# no dependency on any C library or scipy. Reuses exp_inexact_f64's Cody-Waite
# reduction, degree-12 minimax polynomial, and FastTwoSum(1.0, r).
# Main loop processes 8 elements (two independent 4-lane AVX2 vectors), loading
# both inputs before storing so out may alias x safely.

.text
.globl expit_inexact_f64
.type expit_inexact_f64, @function
.p2align 4
expit_inexact_f64:
    vbroadcastsd ymm15, [rip + .Labs_mask]
    vbroadcastsd ymm14, [rip + .Lfast_max]
    vbroadcastsd ymm13, [rip + .Linv_ln2]
    vbroadcastsd ymm12, [rip + .Lmagic_bias]
    vbroadcastsd ymm11, [rip + .Lln2_hi]
    vbroadcastsd ymm10, [rip + .Lln2_lo]

    cmp     rdx, 8
    jb      .Lvec4

.p2align 4
.Lvec8:
    vmovupd ymm0, [rdi]                 # xA
    vmovupd ymm1, [rdi + 32]            # xB

    vandpd  ymm2, ymm0, ymm15           # |xA|
    vandpd  ymm3, ymm1, ymm15           # |xB|
    vpcmpgtq ymm4, ymm2, ymm14          # |xA| > 708.0 (bit 63 is 0 -> unsigned >)
    vpcmpgtq ymm5, ymm3, ymm14          # |xB| > 708.0
    vpor    ymm4, ymm4, ymm5
    vptest  ymm4, ymm4
    jnz     .Lvec8_slow

    vbroadcastsd ymm15, [rip + .Lsign_bit]
    vxorpd  ymm0, ymm0, ymm15           # zA = -xA
    vxorpd  ymm1, ymm1, ymm15           # zB = -xB

    vmovapd ymm2, ymm12
    vmovapd ymm3, ymm12
    vfmadd231pd ymm2, ymm0, ymm13       # k_magicA
    vfmadd231pd ymm3, ymm1, ymm13       # k_magicB

    vsubpd  ymm4, ymm2, ymm12           # kA
    vsubpd  ymm5, ymm3, ymm12           # kB
    vpsllq  ymm2, ymm2, 52              # scaleA = 2^kA
    vpsllq  ymm3, ymm3, 52              # scaleB = 2^kB

    vfnmadd231pd ymm0, ymm4, ymm11
    vfnmadd231pd ymm1, ymm5, ymm11
    vfnmadd231pd ymm0, ymm4, ymm10      # rA
    vfnmadd231pd ymm1, ymm5, ymm10      # rB

    vmulpd  ymm4, ymm0, ymm0            # r2A
    vmulpd  ymm5, ymm1, ymm1            # r2B

    vbroadcastsd ymm6, [rip + .Lc12]
    vbroadcastsd ymm8, [rip + .Lc11]
    vmovapd ymm7, ymm6
    vmovapd ymm9, ymm8

    vbroadcastsd ymm15, [rip + .Lc10]
    vfmadd213pd ymm6, ymm4, ymm15
    vfmadd213pd ymm7, ymm5, ymm15

    vbroadcastsd ymm15, [rip + .Lc8]
    vfmadd213pd ymm6, ymm4, ymm15
    vfmadd213pd ymm7, ymm5, ymm15
    vbroadcastsd ymm15, [rip + .Lc9]
    vfmadd213pd ymm8, ymm4, ymm15
    vfmadd213pd ymm9, ymm5, ymm15

    vbroadcastsd ymm15, [rip + .Lc6]
    vfmadd213pd ymm6, ymm4, ymm15
    vfmadd213pd ymm7, ymm5, ymm15
    vbroadcastsd ymm15, [rip + .Lc7]
    vfmadd213pd ymm8, ymm4, ymm15
    vfmadd213pd ymm9, ymm5, ymm15

    vbroadcastsd ymm15, [rip + .Lc4]
    vfmadd213pd ymm6, ymm4, ymm15
    vfmadd213pd ymm7, ymm5, ymm15
    vbroadcastsd ymm15, [rip + .Lc5]
    vfmadd213pd ymm8, ymm4, ymm15
    vfmadd213pd ymm9, ymm5, ymm15

    vbroadcastsd ymm15, [rip + .Lc2]
    vfmadd213pd ymm6, ymm4, ymm15
    vfmadd213pd ymm7, ymm5, ymm15
    vbroadcastsd ymm15, [rip + .Lc3]
    vfmadd213pd ymm8, ymm4, ymm15
    vfmadd213pd ymm9, ymm5, ymm15

    vfmadd231pd ymm6, ymm8, ymm0        # pA
    vfmadd231pd ymm7, ymm9, ymm1        # pB

    vbroadcastsd ymm15, [rip + .Lone]
    vaddpd  ymm8, ymm15, ymm0           # s_hiA
    vaddpd  ymm9, ymm15, ymm1           # s_hiB
    vsubpd  ymm15, ymm15, ymm8
    vaddpd  ymm0, ymm15, ymm0           # s_loA
    vbroadcastsd ymm15, [rip + .Lone]
    vsubpd  ymm15, ymm15, ymm9
    vaddpd  ymm1, ymm15, ymm1           # s_loB
    vfmadd231pd ymm0, ymm4, ymm6
    vfmadd231pd ymm1, ymm5, ymm7
    vaddpd  ymm0, ymm8, ymm0            # exp(rA)
    vaddpd  ymm1, ymm9, ymm1            # exp(rB)
    vmulpd  ymm0, ymm0, ymm2            # exp(-xA)
    vmulpd  ymm1, ymm1, ymm3            # exp(-xB)
    vbroadcastsd ymm15, [rip + .Lone]
    vaddpd  ymm0, ymm0, ymm15
    vaddpd  ymm1, ymm1, ymm15
    vdivpd  ymm0, ymm15, ymm0
    vdivpd  ymm1, ymm15, ymm1

    vbroadcastsd ymm15, [rip + .Labs_mask]
    vmovupd [rsi], ymm0
    vmovupd [rsi + 32], ymm1
    add     rdi, 64
    add     rsi, 64
    sub     rdx, 8
    cmp     rdx, 8
    jae     .Lvec8
    jmp     .Lvec4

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
    vbroadcastsd ymm15, [rip + .Labs_mask]
    vbroadcastsd ymm14, [rip + .Lfast_max]
    vbroadcastsd ymm13, [rip + .Linv_ln2]
    vbroadcastsd ymm12, [rip + .Lmagic_bias]
    vbroadcastsd ymm11, [rip + .Lln2_hi]
    vbroadcastsd ymm10, [rip + .Lln2_lo]
    sub     rdx, 8
    cmp     rdx, 8
    jae     .Lvec8

.Lvec4:
    cmp     rdx, 4
    jb      .Ltail

    vmovupd ymm0, [rdi]
    vandpd  ymm2, ymm0, ymm15
    vpcmpgtq ymm4, ymm2, ymm14
    vptest  ymm4, ymm4
    jnz     .Ltail

    vxorpd  ymm0, ymm0, [rip + .Lsign_bit_v]
    vmovapd ymm2, ymm12
    vfmadd231pd ymm2, ymm0, ymm13
    vsubpd  ymm4, ymm2, ymm12
    vpsllq  ymm2, ymm2, 52

    vfnmadd231pd ymm0, ymm4, ymm11
    vfnmadd231pd ymm0, ymm4, ymm10
    vmulpd  ymm4, ymm0, ymm0

    vbroadcastsd ymm6, [rip + .Lc12]
    vbroadcastsd ymm8, [rip + .Lc11]
    vfmadd213pd ymm6, ymm4, [rip + .Lc10_v]
    vfmadd213pd ymm6, ymm4, [rip + .Lc8_v]
    vfmadd213pd ymm8, ymm4, [rip + .Lc9_v]
    vfmadd213pd ymm6, ymm4, [rip + .Lc6_v]
    vfmadd213pd ymm8, ymm4, [rip + .Lc7_v]
    vfmadd213pd ymm6, ymm4, [rip + .Lc4_v]
    vfmadd213pd ymm8, ymm4, [rip + .Lc5_v]
    vfmadd213pd ymm6, ymm4, [rip + .Lc2_v]
    vfmadd213pd ymm8, ymm4, [rip + .Lc3_v]

    vfmadd231pd ymm6, ymm8, ymm0
    vmovapd ymm9, [rip + .Lone_v]
    vaddpd  ymm8, ymm9, ymm0
    vsubpd  ymm9, ymm9, ymm8
    vaddpd  ymm0, ymm9, ymm0
    vfmadd231pd ymm0, ymm4, ymm6
    vaddpd  ymm0, ymm8, ymm0
    vmulpd  ymm0, ymm0, ymm2
    vmovapd ymm9, [rip + .Lone_v]
    vaddpd  ymm0, ymm0, ymm9
    vdivpd  ymm0, ymm9, ymm0

    vmovupd [rsi], ymm0
    add     rdi, 32
    add     rsi, 32
    sub     rdx, 4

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
# Scalar fallback: xmm0 = x -> xmm0 = expit(x), returns via r10.
# Preserves rdi, rsi, rdx, r8.
# ---------------------------------------------------------------------------
.Lscalar:
    vmovq   rax, xmm0
    mov     rcx, rax
    mov     r9, 0x7fffffffffffffff
    and     rcx, r9
    mov     r11, 0x7ff0000000000000
    cmp     rcx, r11
    ja      .Lsc_nan
    je      .Lsc_inf

    mov     r11, 0x4086200000000000     # 708.0
    cmp     rcx, r11
    jbe     .Lsc_fast

    test    rax, rax
    jns     .Lsc_one

    mov     r11, 0x40862e42fefa39f0     # | -709.78271289338409 |
    cmp     rcx, r11
    jae     .Lsc_zero

    # (-709.78271289338409, -708.0): expit(x) == exp(x) via split exponent.
    vmulsd  xmm1, xmm0, [rip + .Linv_ln2]
    vroundsd xmm1, xmm1, xmm1, 8
    vcvttsd2si rax, xmm1

    vfnmadd231sd xmm0, xmm1, [rip + .Lln2_hi]
    vfnmadd231sd xmm0, xmm1, [rip + .Lln2_lo]
    vmulsd  xmm2, xmm0, xmm0

    vmovsd  xmm3, [rip + .Lc12]
    vfmadd213sd xmm3, xmm0, [rip + .Lc11]
    vfmadd213sd xmm3, xmm0, [rip + .Lc10]
    vfmadd213sd xmm3, xmm0, [rip + .Lc9]
    vfmadd213sd xmm3, xmm0, [rip + .Lc8]
    vfmadd213sd xmm3, xmm0, [rip + .Lc7]
    vfmadd213sd xmm3, xmm0, [rip + .Lc6]
    vfmadd213sd xmm3, xmm0, [rip + .Lc5]
    vfmadd213sd xmm3, xmm0, [rip + .Lc4]
    vfmadd213sd xmm3, xmm0, [rip + .Lc3]
    vfmadd213sd xmm3, xmm0, [rip + .Lc2]

    vmovsd  xmm4, [rip + .Lone]
    vaddsd  xmm5, xmm4, xmm0
    vsubsd  xmm4, xmm4, xmm5
    vaddsd  xmm0, xmm4, xmm0
    vfmadd231sd xmm0, xmm2, xmm3
    vaddsd  xmm0, xmm5, xmm0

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

.Lsc_fast:
    vxorpd  xmm0, xmm0, [rip + .Lsign_bit]
    vmovsd  xmm1, [rip + .Lmagic_bias]
    vfmadd231sd xmm1, xmm0, [rip + .Linv_ln2]
    vsubsd  xmm2, xmm1, [rip + .Lmagic_bias]
    vmovq   rcx, xmm1
    shl     rcx, 52
    vmovq   xmm1, rcx
    vfnmadd231sd xmm0, xmm2, [rip + .Lln2_hi]
    vfnmadd231sd xmm0, xmm2, [rip + .Lln2_lo]
    vmulsd  xmm2, xmm0, xmm0

    vmovsd  xmm3, [rip + .Lc12]
    vfmadd213sd xmm3, xmm0, [rip + .Lc11]
    vfmadd213sd xmm3, xmm0, [rip + .Lc10]
    vfmadd213sd xmm3, xmm0, [rip + .Lc9]
    vfmadd213sd xmm3, xmm0, [rip + .Lc8]
    vfmadd213sd xmm3, xmm0, [rip + .Lc7]
    vfmadd213sd xmm3, xmm0, [rip + .Lc6]
    vfmadd213sd xmm3, xmm0, [rip + .Lc5]
    vfmadd213sd xmm3, xmm0, [rip + .Lc4]
    vfmadd213sd xmm3, xmm0, [rip + .Lc3]
    vfmadd213sd xmm3, xmm0, [rip + .Lc2]

    vmovsd  xmm4, [rip + .Lone]
    vaddsd  xmm5, xmm4, xmm0
    vsubsd  xmm4, xmm4, xmm5
    vaddsd  xmm0, xmm4, xmm0
    vfmadd231sd xmm0, xmm2, xmm3
    vaddsd  xmm0, xmm5, xmm0
    vmulsd  xmm0, xmm0, xmm1
    vmovsd  xmm4, [rip + .Lone]
    vaddsd  xmm0, xmm0, xmm4
    vdivsd  xmm0, xmm4, xmm0
    jmp     r10

.Lsc_inf:
    test    rax, rax
    js      .Lsc_zero
.Lsc_one:
    vmovsd  xmm0, [rip + .Lone]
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
.Lsign_bit_v: .quad 0x8000000000000000, 0x8000000000000000, 0x8000000000000000, 0x8000000000000000
.Lc2_v:       .quad 0x3fe0000000000000, 0x3fe0000000000000, 0x3fe0000000000000, 0x3fe0000000000000
.Lc3_v:       .quad 0x3fc555555555555d, 0x3fc555555555555d, 0x3fc555555555555d, 0x3fc555555555555d
.Lc4_v:       .quad 0x3fa555555555555a, 0x3fa555555555555a, 0x3fa555555555555a, 0x3fa555555555555a
.Lc5_v:       .quad 0x3f81111111110326, 0x3f81111111110326, 0x3f81111111110326, 0x3f81111111110326
.Lc6_v:       .quad 0x3f56c16c16c09b31, 0x3f56c16c16c09b31, 0x3f56c16c16c09b31, 0x3f56c16c16c09b31
.Lc7_v:       .quad 0x3f2a01a01ac341d6, 0x3f2a01a01ac341d6, 0x3f2a01a01ac341d6, 0x3f2a01a01ac341d6
.Lc8_v:       .quad 0x3efa01a022d9af27, 0x3efa01a022d9af27, 0x3efa01a022d9af27, 0x3efa01a022d9af27
.Lc9_v:       .quad 0x3ec71ddfd4e9603d, 0x3ec71ddfd4e9603d, 0x3ec71ddfd4e9603d, 0x3ec71ddfd4e9603d
.Lc10_v:      .quad 0x3e927e30d8f13aa1, 0x3e927e30d8f13aa1, 0x3e927e30d8f13aa1, 0x3e927e30d8f13aa1
.Lone_v:      .quad 0x3ff0000000000000, 0x3ff0000000000000, 0x3ff0000000000000, 0x3ff0000000000000
.p2align 3
.Labs_mask:   .quad 0x7fffffffffffffff
.Lsign_bit:   .quad 0x8000000000000000
.Lfast_max:   .quad 0x4086200000000000
.Linv_ln2:    .quad 0x3ff71547652b82fe
.Lmagic_bias: .quad 0x43380000000003ff
.Lln2_hi:     .quad 0x3fe62e42fefa3000
.Lln2_lo:     .quad 0x3d53de6af278ece6
.Lone:        .quad 0x3ff0000000000000
.Lc2:         .quad 0x3fe0000000000000
.Lc3:         .quad 0x3fc555555555555d
.Lc4:         .quad 0x3fa555555555555a
.Lc5:         .quad 0x3f81111111110326
.Lc6:         .quad 0x3f56c16c16c09b31
.Lc7:         .quad 0x3f2a01a01ac341d6
.Lc8:         .quad 0x3efa01a022d9af27
.Lc9:         .quad 0x3ec71ddfd4e9603d
.Lc10:        .quad 0x3e927e30d8f13aa1
.Lc11:        .quad 0x3e5af5ec83abb276
.Lc12:        .quad 0x3e2235e8a2aac2ab

.section .note.GNU-stack,"",@progbits
