.intel_syntax noprefix
# void pow_int_inexact_f64(const double *x, double *out, size_t n, int64_t k);
#
# rdi = x, rsi = out, rdx = n, rcx = k.  out[i] = x[i] ** k within 1 ULP.
#
# Clean-room IEEE-754 float64 small-integer power for k in [-16, -2] U [2, 16].
# No lookup table of math values and no calls to any C library.
#
# Fast paths:
#   - k == 2: pure AVX2 vmulpd (8 elements per iteration, exact to 0.5 ULP).
#   - |k| in [2, 16]: double-double FMA binary exponentiation (8 elements per
#     iteration, two independent 4-lane AVX2 vectors), with a 4-instruction
#     double-double reciprocal when k < 0.
#
# Every lane is checked in integer registers against a per-|k| safe magnitude
# interval [2^(-floor(800/|k|)), 2^(floor(800/|k|))]. Lanes outside that
# interval (0, subnormal, overflow/underflow, inf, NaN) go to .Lscalar, which
# normalizes |x| = m * 2^e, runs DD binary exponentiation on m, and scales by
# exact powers of two with split-exponent subnormal handling.
#
# Loads precede stores in every loop iteration so out may alias x safely and
# close-placement stalls are avoided.

.text
.globl pow_int_inexact_f64
.type pow_int_inexact_f64, @function
.p2align 4
pow_int_inexact_f64:
    # ak = |k| in r8, neg_k flag in r9d.
    mov     r8, rcx
    xor     r9d, r9d
    test    rcx, rcx
    jns     .Lcheck_k2
    neg     r8
    mov     r9d, 1

.Lcheck_k2:
    cmp     rcx, 2
    je      .Lk2_vec8

    lea     rax, [rip + .Lbounds]
    mov     r10, r8
    shl     r10, 4
    vbroadcastsd ymm12, [rip + .Lone]
    vbroadcastsd ymm13, [rip + .Labs_mask]
    vbroadcastsd ymm14, [rax + r10]         # lo_bits
    vbroadcastsd ymm15, [rax + r10 + 8]     # span_bits = hi_bits - lo_bits
    vpxor   ymm15, ymm15, [rip + .Lsign_v]  # span_biased for signed vpcmpgtq

    cmp     rdx, 8
    jb      .Lvec4

# ---------------------------------------------------------------------------
# Main loop: 8 elements (two independent 4-lane AVX2 vectors) per iteration.
# Pinned: ymm12 = 1.0, ymm13 = ABS_MASK, ymm14 = LO_BITS, ymm15 = SPAN_BIASED.
# ---------------------------------------------------------------------------
.p2align 4
.Lvec8:
    vmovupd ymm0, [rdi]                     # xA
    vmovupd ymm1, [rdi + 32]                # xB

    vandpd  ymm2, ymm0, ymm13               # |xA|
    vandpd  ymm3, ymm1, ymm13               # |xB|
    vpsubq  ymm2, ymm2, ymm14               # |xA| - lo_bits
    vpsubq  ymm3, ymm3, ymm14               # |xB| - lo_bits
    vpxor   ymm2, ymm2, [rip + .Lsign_v]
    vpxor   ymm3, ymm3, [rip + .Lsign_v]
    vpcmpgtq ymm2, ymm2, ymm15
    vpcmpgtq ymm3, ymm3, ymm15
    vpor    ymm2, ymm2, ymm3
    vptest  ymm2, ymm2
    jnz     .Lvec8_slow

    vxorpd  ymm2, ymm2, ymm2                # blA = 0
    vxorpd  ymm3, ymm3, ymm3                # blB = 0
    vmovapd ymm4, ymm12                     # rhA = 1.0
    vmovapd ymm5, ymm12                     # rhB = 1.0
    vxorpd  ymm6, ymm6, ymm6                # rlA = 0
    vxorpd  ymm7, ymm7, ymm7                # rlB = 0
    mov     rax, r8                         # rem = |k|

.Ldd_bit:
    test    al, 1
    jz      .Ldd_sq_check

    # rA = rA * bA (DD mul)
    vmulpd      ymm8, ymm4, ymm0
    vmulpd      ymm9, ymm5, ymm1
    vmovapd     ymm10, ymm4
    vmovapd     ymm11, ymm5
    vfmsub213pd ymm10, ymm0, ymm8
    vfmsub213pd ymm11, ymm1, ymm9
    vfmadd231pd ymm10, ymm4, ymm2
    vfmadd231pd ymm11, ymm5, ymm3
    vfmadd231pd ymm10, ymm6, ymm0
    vfmadd231pd ymm11, ymm7, ymm1
    vaddpd      ymm4, ymm8, ymm10
    vaddpd      ymm5, ymm9, ymm11
    vsubpd      ymm8, ymm8, ymm4
    vsubpd      ymm9, ymm9, ymm5
    vaddpd      ymm6, ymm8, ymm10
    vaddpd      ymm7, ymm9, ymm11

.Ldd_sq_check:
    shr     rax, 1
    jz      .Ldd_done

    # bA = bA * bA, bB = bB * bB (DD square)
    vmulpd      ymm8, ymm0, ymm0
    vmulpd      ymm9, ymm1, ymm1
    vmovapd     ymm10, ymm0
    vmovapd     ymm11, ymm1
    vfmsub213pd ymm10, ymm0, ymm8
    vfmsub213pd ymm11, ymm1, ymm9
    vaddpd      ymm2, ymm2, ymm2            # 2 * blA
    vaddpd      ymm3, ymm3, ymm3            # 2 * blB
    vfmadd231pd ymm10, ymm0, ymm2
    vfmadd231pd ymm11, ymm1, ymm3
    vaddpd      ymm0, ymm8, ymm10
    vaddpd      ymm1, ymm9, ymm11
    vsubpd      ymm8, ymm8, ymm0
    vsubpd      ymm9, ymm9, ymm1
    vaddpd      ymm2, ymm8, ymm10
    vaddpd      ymm3, ymm9, ymm11
    jmp     .Ldd_bit

.Ldd_done:
    test    r9d, r9d
    jnz     .Lvec8_recip
    vaddpd  ymm0, ymm4, ymm6
    vaddpd  ymm1, ymm5, ymm7
    jmp     .Lvec8_store

.Lvec8_recip:
    vdivpd      ymm0, ymm12, ymm4
    vdivpd      ymm1, ymm12, ymm5
    vmovapd     ymm2, ymm12
    vmovapd     ymm3, ymm12
    vfnmadd231pd ymm2, ymm4, ymm0
    vfnmadd231pd ymm3, ymm5, ymm1
    vfnmadd231pd ymm2, ymm6, ymm0
    vfnmadd231pd ymm3, ymm7, ymm1
    vfmadd213pd ymm0, ymm2, ymm0
    vfmadd213pd ymm1, ymm3, ymm1

.Lvec8_store:
    vmovupd [rsi], ymm0
    vmovupd [rsi + 32], ymm1
    add     rdi, 64
    add     rsi, 64
    sub     rdx, 8
    cmp     rdx, 8
    jae     .Lvec8
    jmp     .Lvec4

.Lvec8_slow:
    mov     dword ptr [rsp - 8], 8
.Lvec8_slow_loop:
    vmovsd  xmm0, [rdi]
    lea     r10, [rip + .Lvec8_slow_ret]
    jmp     .Lscalar
.Lvec8_slow_ret:
    vmovsd  [rsi], xmm0
    add     rdi, 8
    add     rsi, 8
    dec     dword ptr [rsp - 8]
    jnz     .Lvec8_slow_loop
    sub     rdx, 8
    cmp     rdx, 8
    jae     .Lvec8

# ---------------------------------------------------------------------------
# 4-element tail.
# ---------------------------------------------------------------------------
.Lvec4:
    cmp     rdx, 4
    jb      .Ltail

    vmovupd ymm0, [rdi]
    vandpd  ymm2, ymm0, ymm13
    vpsubq  ymm2, ymm2, ymm14
    vpxor   ymm2, ymm2, [rip + .Lsign_v]
    vpcmpgtq ymm2, ymm2, ymm15
    vptest  ymm2, ymm2
    jnz     .Ltail

    vxorpd  ymm2, ymm2, ymm2
    vmovapd ymm4, ymm12
    vxorpd  ymm6, ymm6, ymm6
    mov     rax, r8

.Ldd4_bit:
    test    al, 1
    jz      .Ldd4_sq_check
    vmulpd      ymm8, ymm4, ymm0
    vmovapd     ymm10, ymm4
    vfmsub213pd ymm10, ymm0, ymm8
    vfmadd231pd ymm10, ymm4, ymm2
    vfmadd231pd ymm10, ymm6, ymm0
    vaddpd      ymm4, ymm8, ymm10
    vsubpd      ymm8, ymm8, ymm4
    vaddpd      ymm6, ymm8, ymm10

.Ldd4_sq_check:
    shr     rax, 1
    jz      .Ldd4_done
    vmulpd      ymm8, ymm0, ymm0
    vmovapd     ymm10, ymm0
    vfmsub213pd ymm10, ymm0, ymm8
    vaddpd      ymm2, ymm2, ymm2
    vfmadd231pd ymm10, ymm0, ymm2
    vaddpd      ymm0, ymm8, ymm10
    vsubpd      ymm8, ymm8, ymm0
    vaddpd      ymm2, ymm8, ymm10
    jmp     .Ldd4_bit

.Ldd4_done:
    test    r9d, r9d
    jnz     .Lvec4_recip
    vaddpd  ymm0, ymm4, ymm6
    jmp     .Lvec4_store

.Lvec4_recip:
    vdivpd      ymm0, ymm12, ymm4
    vmovapd     ymm2, ymm12
    vfnmadd231pd ymm2, ymm4, ymm0
    vfnmadd231pd ymm2, ymm6, ymm0
    vfmadd213pd ymm0, ymm2, ymm0

.Lvec4_store:
    vmovupd [rsi], ymm0
    add     rdi, 32
    add     rsi, 32
    sub     rdx, 4

# ---------------------------------------------------------------------------
# Scalar tail: 0..3 elements remaining.
# ---------------------------------------------------------------------------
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
# Fast path for k == 2: exact single multiply x * x.
# ---------------------------------------------------------------------------
.p2align 4
.Lk2_vec8:
    cmp     rdx, 8
    jb      .Lk2_vec4
    vmovupd ymm0, [rdi]
    vmovupd ymm1, [rdi + 32]
    vmulpd  ymm0, ymm0, ymm0
    vmulpd  ymm1, ymm1, ymm1
    vmovupd [rsi], ymm0
    vmovupd [rsi + 32], ymm1
    add     rdi, 64
    add     rsi, 64
    sub     rdx, 8
    jmp     .Lk2_vec8
.Lk2_vec4:
    cmp     rdx, 4
    jb      .Lk2_tail
    vmovupd ymm0, [rdi]
    vmulpd  ymm0, ymm0, ymm0
    vmovupd [rsi], ymm0
    add     rdi, 32
    add     rsi, 32
    sub     rdx, 4
.Lk2_tail:
    test    rdx, rdx
    jz      .Lk2_done
    vmovsd  xmm0, [rdi]
    vmulsd  xmm0, xmm0, xmm0
    vmovsd  [rsi], xmm0
    add     rdi, 8
    add     rsi, 8
    dec     rdx
    jmp     .Lk2_tail
.Lk2_done:
    vzeroupper
    ret

# ---------------------------------------------------------------------------
# Scalar fallback: xmm0 = x -> xmm0 = x ** k, returns via r10.
# Preserves rdi, rsi, rdx, rcx, r8, r9, ymm12..ymm15, [rsp - 8].
# Uses rax, r11, [rsp - 16] (sign bit), xmm0..xmm7.
# ---------------------------------------------------------------------------
.Lscalar:
    vmovq   rax, xmm0
    mov     r11, rax
    mov     qword ptr [rsp - 16], rax       # save raw bits (sign bit)
    mov     rax, 0x7fffffffffffffff
    and     r11, rax                        # abs_bits
    mov     rax, 0x7ff0000000000000
    cmp     r11, rax
    ja      .Lsc_nan
    je      .Lsc_inf
    test    r11, r11
    jz      .Lsc_zero

    # Compute out_sign = (signbit(x) && (ak & 1)) ? SIGN : 0, keep in [rsp - 16].
    mov     rax, qword ptr [rsp - 16]
    mov     qword ptr [rsp - 24], 0
    test    r8b, 1
    jz      .Lsc_norm
    mov     qword ptr [rsp - 24], rax       # sign bit in bit 63

.Lsc_norm:
    vmovq   xmm0, r11                       # ax = |x|
    xor     eax, eax                        # e_adj = 0
    mov     [rsp - 32], rax
    mov     rax, 0x0010000000000000
    cmp     r11, rax
    jae     .Lsc_normal
    # Subnormal: multiply by 2^54 (0x4350000000000000).
    vmulsd  xmm0, xmm0, [rip + .Ltwo54]
    vmovq   r11, xmm0
    mov     qword ptr [rsp - 32], -54

.Lsc_normal:
    mov     rax, r11
    shr     rax, 52
    sub     rax, 1023
    add     rax, qword ptr [rsp - 32]       # e
    imul    rax, rcx                        # total_e = k * e
    mov     [rsp - 32], rax

    # Set m exponent to 1023 (m in [1, 2)).
    mov     rax, 0x000fffffffffffff
    and     r11, rax
    mov     rax, 0x3ff0000000000000
    or      r11, rax
    vmovq   xmm0, r11                       # bh = m
    vxorpd  xmm1, xmm1, xmm1                # bl = 0
    vmovsd  xmm2, [rip + .Lone]             # rh = 1.0
    vxorpd  xmm3, xmm3, xmm3                # rl = 0
    mov     rax, r8                         # rem = |k|

.Lsc_dd_bit:
    test    al, 1
    jz      .Lsc_dd_sq_check
    vmulsd      xmm4, xmm2, xmm0
    vmovsd      xmm5, xmm2, xmm2
    vfmsub213sd xmm5, xmm0, xmm4
    vfmadd231sd xmm5, xmm2, xmm1
    vfmadd231sd xmm5, xmm3, xmm0
    vaddsd      xmm2, xmm4, xmm5
    vsubsd      xmm4, xmm4, xmm2
    vaddsd      xmm3, xmm4, xmm5

.Lsc_dd_sq_check:
    shr     rax, 1
    jz      .Lsc_dd_done
    vmulsd      xmm4, xmm0, xmm0
    vmovsd      xmm5, xmm0, xmm0
    vfmsub213sd xmm5, xmm0, xmm4
    vaddsd      xmm6, xmm1, xmm1
    vfmadd231sd xmm5, xmm0, xmm6
    vaddsd      xmm0, xmm4, xmm5
    vsubsd      xmm4, xmm4, xmm0
    vaddsd      xmm1, xmm4, xmm5
    jmp     .Lsc_dd_bit

.Lsc_dd_done:
    test    r9d, r9d
    jz      .Lsc_normalize_res
    vmovsd      xmm6, [rip + .Lone]
    vdivsd      xmm4, xmm6, xmm2            # inv_hi = 1.0 / rh
    vmovsd      xmm5, xmm6, xmm6            # 1.0
    vfnmadd231sd xmm5, xmm2, xmm4           # 1.0 - rh*inv_hi
    vfnmadd231sd xmm5, xmm3, xmm4           # err
    vmulsd      xmm5, xmm4, xmm5            # inv_hi * err
    vaddsd      xmm2, xmm4, xmm5            # rh'
    vsubsd      xmm4, xmm4, xmm2
    vaddsd      xmm3, xmm4, xmm5            # rl'

.Lsc_normalize_res:
    vmovq   r11, xmm2
    mov     rax, r11
    shr     rax, 52
    and     rax, 0x7ff
    sub     rax, 1023                       # rm_exp
    add     qword ptr [rsp - 32], rax       # total_e += rm_exp
    mov     qword ptr [rsp - 40], rax       # save rm_exp

    mov     rax, 0x000fffffffffffff
    and     r11, rax
    mov     rax, 0x3ff0000000000000
    or      r11, rax
    vmovq   xmm2, r11                       # rh in [1, 2)

    mov     rax, 1023
    sub     rax, qword ptr [rsp - 40]       # 1023 - rm_exp
    shl     rax, 52
    vmovq   xmm4, rax                       # 2^(-rm_exp)
    vmulsd  xmm3, xmm3, xmm4                # rl scaled
    vaddsd  xmm0, xmm2, xmm3                # res_m in [1, 2]

    mov     rax, qword ptr [rsp - 32]       # total_e
    cmp     rax, 1023
    jg      .Lsc_overflow
    cmp     rax, -1075
    jl      .Lsc_underflow
    cmp     rax, -1022
    jl      .Lsc_subnormal

    add     rax, 1023
    shl     rax, 52
    vmovq   xmm1, rax
    vmulsd  xmm0, xmm0, xmm1
    jmp     .Lsc_apply_sign

.Lsc_subnormal:
    mov     r11, rax
    sar     r11, 1                          # s1 = total_e >> 1
    sub     rax, r11                        # s2 = total_e - s1
    add     r11, 1023
    add     rax, 1023
    shl     r11, 52
    shl     rax, 52
    vmovq   xmm1, r11
    vmovq   xmm2, rax
    vmulsd  xmm0, xmm0, xmm1
    vmulsd  xmm0, xmm0, xmm2
    jmp     .Lsc_apply_sign

.Lsc_overflow:
    vmovsd  xmm0, [rip + .Ldbl_max]
    vmulsd  xmm0, xmm0, xmm0
    jmp     .Lsc_apply_sign

.Lsc_underflow:
    vmovsd  xmm0, [rip + .Ldbl_min]
    vmulsd  xmm0, xmm0, xmm0

.Lsc_apply_sign:
    cmp     qword ptr [rsp - 24], 0
    jns     .Lsc_ret
    vxorpd  xmm0, xmm0, [rip + .Lsign_mask]
.Lsc_ret:
    jmp     r10

.Lsc_zero:
    mov     rax, qword ptr [rsp - 16]
    mov     r11, 0x8000000000000000
    and     rax, r11
    test    r8b, 1
    jnz     .Lsc_zero_signed
    xor     eax, eax
.Lsc_zero_signed:
    test    r9d, r9d
    jnz     .Lsc_zero_negk
    vmovq   xmm0, rax                       # +/-0.0, no flag
    jmp     r10
.Lsc_zero_negk:
    mov     r11, 0x3ff0000000000000
    or      rax, r11
    vmovq   xmm0, rax                       # +/-1.0
    vxorpd  xmm1, xmm1, xmm1
    vdivsd  xmm0, xmm0, xmm1                # +/-inf + FE_DIVBYZERO
    jmp     r10

.Lsc_inf:
    mov     rax, qword ptr [rsp - 16]
    mov     r11, 0x8000000000000000
    and     rax, r11
    test    r8b, 1
    jnz     .Lsc_inf_signed
    xor     eax, eax
.Lsc_inf_signed:
    test    r9d, r9d
    jz      .Lsc_inf_posk
    vmovq   xmm0, rax                       # +/-0.0, no flag
    jmp     r10
.Lsc_inf_posk:
    mov     r11, 0x7ff0000000000000
    or      rax, r11
    vmovq   xmm0, rax                       # +/-inf, no flag
    jmp     r10

.Lsc_nan:
    vaddsd  xmm0, xmm0, xmm0                # quiet sNaN + FE_INVALID, preserve qNaN
    jmp     r10

# ---------------------------------------------------------------------------
# Per-|k| safe magnitude bounds: (lo_bits, span_bits) for hi_exp = floor(800/|k|).
# ---------------------------------------------------------------------------
.section .rodata
.p2align 5
.Lsign_v:    .quad 0x8000000000000000, 0x8000000000000000, 0x8000000000000000, 0x8000000000000000
.p2align 4
.Lbounds:
    .quad 0x0000000000000000, 0x0000000000000000  # |k|=0 (unused)
    .quad 0x0000000000000000, 0x0000000000000000  # |k|=1 (unused)
    .quad 0x26f0000000000000, 0x3200000000000000  # |k|=2:  hi_exp=400
    .quad 0x2f50000000000000, 0x2140000000000000  # |k|=3:  hi_exp=266
    .quad 0x3370000000000000, 0x1900000000000000  # |k|=4:  hi_exp=200
    .quad 0x35f0000000000000, 0x1400000000000000  # |k|=5:  hi_exp=160
    .quad 0x37a0000000000000, 0x10a0000000000000  # |k|=6:  hi_exp=133
    .quad 0x38d0000000000000, 0x0e40000000000000  # |k|=7:  hi_exp=114
    .quad 0x39b0000000000000, 0x0c80000000000000  # |k|=8:  hi_exp=100
    .quad 0x3a70000000000000, 0x0b00000000000000  # |k|=9:  hi_exp=88
    .quad 0x3af0000000000000, 0x0a00000000000000  # |k|=10: hi_exp=80
    .quad 0x3b70000000000000, 0x0900000000000000  # |k|=11: hi_exp=72
    .quad 0x3bd0000000000000, 0x0840000000000000  # |k|=12: hi_exp=66
    .quad 0x3c20000000000000, 0x07a0000000000000  # |k|=13: hi_exp=61
    .quad 0x3c60000000000000, 0x0720000000000000  # |k|=14: hi_exp=57
    .quad 0x3ca0000000000000, 0x06a0000000000000  # |k|=15: hi_exp=53
    .quad 0x3cd0000000000000, 0x0640000000000000  # |k|=16: hi_exp=50
.p2align 3
.Labs_mask:  .quad 0x7fffffffffffffff
.Lsign_mask: .quad 0x8000000000000000
.Lone:       .quad 0x3ff0000000000000
.Ltwo54:     .quad 0x4350000000000000
.Ldbl_max:   .quad 0x7fefffffffffffff
.Ldbl_min:   .quad 0x0010000000000000

.section .note.GNU-stack,"",@progbits
