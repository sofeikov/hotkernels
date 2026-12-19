.intel_syntax noprefix
# void tan_inexact_f64(const double *x, double *out, size_t n);
#
# rdi = x, rsi = out, rdx = n. out[i] = tan(x[i]) within 0.66 ULP of exact.
#
# Clean-room IEEE-754 double-precision tangent:
#   - Fast path (2^-200 <= |x| < 2^20): 3-piece Cody-Waite reduction mod pi/2
#     (exact Knuth TwoSum + PI2_3 tail) yielding q = k & 1 and (r, rl).
#   - Parallel sin(r) and cos(r) minimax polynomials with (hi, lo) tails.
#   - Select (num, den) by q & 1 via vblendvpd: even -> (s, c), odd -> (-c, s).
#   - Single refined division: inv = 1/den_hi; w = num_hi*inv;
#     rem = (num_hi - w*den_hi) + (num_lo - w*den_lo); res = w + rem*inv.
#   - Slow path handles +-0, subnormals (FE_UNDERFLOW), tiny |x| < 2^-200,
#     large |x| >= 2^20 (clean-room Payne-Hanek mod pi/2), +-inf (FE_INVALID),
#     and NaN (x + x).
#
# Out may alias x exactly.

.text
.globl tan_inexact_f64
.type tan_inexact_f64, @function
.p2align 4
tan_inexact_f64:
    cmp     rdx, 4
    jb      .Ltail

.p2align 4
.Lvec4:
    vmovupd  ymm0, [rdi]                        # x
    vandpd   ymm2, ymm0, [rip + .Labs_mask]     # |x|

    # Domain check: 2^-200 <= |x| < 2^20
    vpcmpgtq ymm3, ymm2, [rip + .Lhi_bound_m1]
    vmovdqa  ymm4, [rip + .Llo_bound]
    vpcmpgtq ymm4, ymm4, ymm2
    vpor     ymm3, ymm3, ymm4
    vptest   ymm3, ymm3
    jnz      .Lvec4_slow

    # Cody-Waite reduction mod pi/2 (exact Knuth TwoSum + PI2_3)
    vmovapd      ymm12, [rip + .Lmagic]
    vmovapd      ymm1, ymm12
    vfmadd231pd  ymm1, ymm0, [rip + .Linv_pi2]  # k_magic
    vsubpd       ymm2, ymm1, ymm12              # k
    vpsllq       ymm6, ymm1, 63                 # q_odd in sign bit

    vfnmadd231pd ymm0, ymm2, [rip + .Lpi2_1]    # r1
    vxorpd       ymm3, ymm2, [rip + .Lsign_bit] # -k
    vmulpd       ymm3, ymm3, [rip + .Lpi2_2]    # w = -k * PI2_2
    vaddpd       ymm4, ymm0, ymm3               # r2 = r1 + w
    vsubpd       ymm5, ymm4, ymm0               # v = r2 - r1
    vsubpd       ymm7, ymm4, ymm5               # r2 - v
    vsubpd       ymm0, ymm0, ymm7               # r1 - (r2 - v)
    vsubpd       ymm3, ymm3, ymm5               # w - v
    vaddpd       ymm0, ymm0, ymm3               # e2
    vfnmadd231pd ymm0, ymm2, [rip + .Lpi2_3]    # r_lo
    vaddpd       ymm1, ymm4, ymm0               # r
    vsubpd       ymm4, ymm4, ymm1               # r2 - r
    vaddpd       ymm0, ymm4, ymm0               # rl

    # r2_hi, r2_lo, rr
    vmulpd       ymm2, ymm1, ymm1               # r2_hi
    vmovapd      ymm3, ymm1
    vfmsub213pd  ymm3, ymm1, ymm2               # r*r - r2_hi
    vaddpd       ymm4, ymm1, ymm1               # 2*r
    vfmadd231pd  ymm3, ymm4, ymm0               # r2_lo
    vaddpd       ymm4, ymm2, ymm3               # rr

    # 2-way Horner P_s(rr) in ymm8 and P_c(rr) in ymm9
    vmulpd       ymm10, ymm4, ymm4              # rr2
    vmovapd      ymm8, [rip + .Ls15]
    vmovapd      ymm11, [rip + .Ls13]
    vfmadd213pd  ymm8, ymm10, [rip + .Ls11]
    vfmadd213pd  ymm11, ymm10, [rip + .Ls9]
    vfmadd213pd  ymm8, ymm10, [rip + .Ls7]
    vfmadd213pd  ymm11, ymm10, [rip + .Ls5]
    vfmadd213pd  ymm8, ymm10, [rip + .Ls3]
    vfmadd231pd  ymm8, ymm11, ymm4              # P_s(rr)

    vmovapd      ymm9, [rip + .Lc16]
    vmovapd      ymm11, [rip + .Lc14]
    vfmadd213pd  ymm9, ymm10, [rip + .Lc12]
    vfmadd213pd  ymm11, ymm10, [rip + .Lc10]
    vfmadd213pd  ymm9, ymm10, [rip + .Lc8]
    vfmadd213pd  ymm11, ymm10, [rip + .Lc6]
    vfmadd213pd  ymm9, ymm10, [rip + .Lc4]
    vfmadd231pd  ymm9, ymm11, ymm4              # P_c(rr)

    # (s_hi, s_lo) in (ymm10, ymm11)
    vmulpd       ymm7, ymm1, ymm2               # r3
    vmovapd      ymm5, ymm1
    vfmsub213pd  ymm5, ymm2, ymm7               # r*r2_hi - r3
    vfmadd231pd  ymm5, ymm1, ymm3               # + r*r2_lo
    vfmadd231pd  ymm5, ymm0, ymm2               # + rl*r2_hi
    vmulpd       ymm5, ymm5, [rip + .Ls3]       # s3 * r3_lo
    vfmadd231pd  ymm5, ymm7, ymm8               # + r3 * P_s
    vaddpd       ymm5, ymm0, ymm5               # s_raw_lo
    vaddpd       ymm10, ymm1, ymm5              # s_hi
    vsubpd       ymm11, ymm1, ymm10             # r - s_hi
    vaddpd       ymm11, ymm11, ymm5             # s_lo

    # (c_hi, c_lo) in (ymm12, ymm13)
    vmovapd      ymm14, [rip + .Lnhalf]
    vmovapd      ymm15, [rip + .Lone]
    vmulpd       ymm2, ymm2, ymm14              # h
    vmulpd       ymm3, ymm3, ymm14              # hl
    vaddpd       ymm7, ymm15, ymm2              # t
    vsubpd       ymm5, ymm15, ymm7              # 1 - t
    vaddpd       ymm5, ymm5, ymm2               # (1 - t) + h
    vaddpd       ymm5, ymm5, ymm3               # + hl
    vmulpd       ymm4, ymm4, ymm4               # rr^2
    vfmadd231pd  ymm5, ymm4, ymm9               # c_raw_lo
    vaddpd       ymm12, ymm7, ymm5              # c_hi
    vsubpd       ymm13, ymm7, ymm12             # t - c_hi
    vaddpd       ymm13, ymm13, ymm5             # c_lo

    # Select (num_hi, num_lo) = q_odd ? (-c_hi, -c_lo) : (s_hi, s_lo)
    #        (den_hi, den_lo) = q_odd ? ( s_hi,  s_lo) : (c_hi, c_lo)
    vxorpd       ymm8, ymm12, [rip + .Lsign_bit]
    vxorpd       ymm9, ymm13, [rip + .Lsign_bit]
    vblendvpd    ymm0, ymm10, ymm8, ymm6        # num_hi
    vblendvpd    ymm1, ymm11, ymm9, ymm6        # num_lo
    vblendvpd    ymm2, ymm12, ymm10, ymm6       # den_hi
    vblendvpd    ymm3, ymm13, ymm11, ymm6       # den_lo

    # Single refined division
    vdivpd       ymm4, ymm15, ymm2              # inv
    vmulpd       ymm5, ymm0, ymm4               # w
    vfnmadd231pd ymm0, ymm5, ymm2               # num_hi - w*den_hi
    vfnmadd231pd ymm1, ymm5, ymm3               # num_lo - w*den_lo
    vaddpd       ymm0, ymm0, ymm1               # rem
    vfmadd231pd  ymm5, ymm0, ymm4               # res

    vmovupd  [rsi], ymm5
    add      rdi, 32
    add      rsi, 32
    sub      rdx, 4
    cmp      rdx, 4
    jae      .Lvec4
    jmp      .Ltail

.Lvec4_slow:
    mov     r8d, 4
.Lvec4_slow_loop:
    vmovsd  xmm0, [rdi]
    lea     r11, [rip + .Lvec4_slow_ret]
    jmp     .Lscalar
.Lvec4_slow_ret:
    vmovsd  [rsi], xmm0
    add     rdi, 8
    add     rsi, 8
    dec     r8d
    jnz     .Lvec4_slow_loop
    sub     rdx, 4
    cmp     rdx, 4
    jae     .Lvec4

.Ltail:
    test    rdx, rdx
    jz      .Ldone
.Ltail_loop:
    vmovsd  xmm0, [rdi]
    lea     r11, [rip + .Ltail_ret]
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

# Scalar fallback: xmm0 = x, returns in xmm0, jumps to r11.
.Lscalar:
    vmovq   rax, xmm0
    movabs  r10, 0x7fffffffffffffff
    mov     rcx, rax
    and     rcx, r10                            # |x|
    # +-0.0 -> x
    test    rcx, rcx
    jz      .Ls_ret
    # Subnormal -> touch x*x (FE_UNDERFLOW), return x
    movabs  r10, 0x0010000000000000
    cmp     rcx, r10
    jb      .Ls_subnormal
    # Tiny normal |x| < 2^-200 -> return x (no flags)
    movabs  r10, 0x3370000000000000
    cmp     rcx, r10
    jb      .Ls_ret
    # inf / NaN
    movabs  r10, 0x7ff0000000000000
    cmp     rcx, r10
    jae     .Ls_inf_nan
    # Huge |x| >= 2^20 -> Payne-Hanek
    movabs  r10, 0x4130000000000000
    cmp     rcx, r10
    jae     .Lsc_ph

    # Cody-Waite scalar
    vmovsd       xmm12, [rip + .Lmagic]
    vmovapd      xmm1, xmm12
    vfmadd231sd  xmm1, xmm0, [rip + .Linv_pi2]  # k_magic
    vsubsd       xmm2, xmm1, xmm12              # k
    vmovq        r9, xmm1                       # q = k_magic & 1
    vfnmadd231sd xmm0, xmm2, [rip + .Lpi2_1]    # r1
    vxorpd       xmm3, xmm2, [rip + .Lsign_bit]
    vmulsd       xmm3, xmm3, [rip + .Lpi2_2]    # w
    vaddsd       xmm4, xmm0, xmm3               # r2
    vsubsd       xmm5, xmm4, xmm0               # v = r2 - r1
    vsubsd       xmm7, xmm4, xmm5               # r2 - v
    vsubsd       xmm0, xmm0, xmm7               # r1 - (r2 - v)
    vsubsd       xmm3, xmm3, xmm5               # w - v
    vaddsd       xmm0, xmm0, xmm3               # e2
    vfnmadd231sd xmm0, xmm2, [rip + .Lpi2_3]    # r_lo
    vaddsd       xmm2, xmm4, xmm0               # r
    vsubsd       xmm4, xmm4, xmm2               # r2 - r
    vaddsd       xmm1, xmm4, xmm0               # rl
    vmovapd      xmm0, xmm2                     # r
    jmp          .Lsc_eval

.Ls_subnormal:
    vmulsd  xmm1, xmm0, xmm0
.Ls_ret:
    jmp     r11

.Ls_inf_nan:
    je      .Ls_inf
    vaddsd  xmm0, xmm0, xmm0
    jmp     r11
.Ls_inf:
    vsubsd  xmm0, xmm0, xmm0                    # qNaN + FE_INVALID
    jmp     r11

.Lsc_ph:
    push    rdx
    push    rbx
    push    r11
    push    r12
    push    r13
    push    r14
    push    r15

    mov     r14, rax                            # save original x bits (for sign)
    mov     r11, rcx
    shr     r11, 52
    sub     r11, 1013                           # p = e + 10 >= 30
    movabs  r12, 0x000fffffffffffff
    and     rcx, r12
    movabs  r12, 0x0010000000000000
    or      rcx, r12                            # m (53-bit significand) in rcx

    mov     rbx, r11
    shr     rbx, 6                              # idx = p >> 6
    lea     r12, [rip + .Ltwo_over_pi]
    lea     r12, [r12 + rbx*8]
    mov     r13, [r12]                          # w0
    mov     r15, [r12 + 8]                      # w1
    mov     rbx, [r12 + 16]                     # w2
    mov     rax, [r12 + 24]                     # w3

    and     r11d, 63                            # sh = p & 63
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
    shr     r9, 62                              # q in {0, 1, 2, 3}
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
    vmovsd      xmm2, [rip + .Lpi2_hi]
    vmovsd      xmm3, [rip + .Lpi2_lo]
    vmulsd      xmm4, xmm0, xmm2
    vmovapd     xmm5, xmm0
    vfmsub213sd xmm5, xmm2, xmm4
    vmulsd      xmm6, xmm1, xmm2
    vfmadd231sd xmm6, xmm0, xmm3
    vaddsd      xmm5, xmm5, xmm6
    vaddsd      xmm0, xmm4, xmm5                # r
    vsubsd      xmm4, xmm4, xmm0
    vaddsd      xmm1, xmm4, xmm5                # rl

    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     r11
    pop     rbx
    pop     rdx

# Shared scalar evaluation: xmm0 = r, xmm1 = rl, r9 bit 0 = q_odd.
.Lsc_eval:
    vmulsd      xmm2, xmm0, xmm0                # r2_hi
    vmovapd     xmm3, xmm0
    vfmsub213sd xmm3, xmm0, xmm2                # r*r - r2_hi
    vaddsd      xmm4, xmm0, xmm0
    vfmadd231sd xmm3, xmm4, xmm1                # r2_lo
    vaddsd      xmm4, xmm2, xmm3                # rr

    vmovsd      xmm8, [rip + .Ls15]
    vfmadd213sd xmm8, xmm4, [rip + .Ls13]
    vfmadd213sd xmm8, xmm4, [rip + .Ls11]
    vfmadd213sd xmm8, xmm4, [rip + .Ls9]
    vfmadd213sd xmm8, xmm4, [rip + .Ls7]
    vfmadd213sd xmm8, xmm4, [rip + .Ls5]
    vfmadd213sd xmm8, xmm4, [rip + .Ls3]

    vmovsd      xmm9, [rip + .Lc16]
    vfmadd213sd xmm9, xmm4, [rip + .Lc14]
    vfmadd213sd xmm9, xmm4, [rip + .Lc12]
    vfmadd213sd xmm9, xmm4, [rip + .Lc10]
    vfmadd213sd xmm9, xmm4, [rip + .Lc8]
    vfmadd213sd xmm9, xmm4, [rip + .Lc6]
    vfmadd213sd xmm9, xmm4, [rip + .Lc4]

    vmulsd      xmm7, xmm0, xmm2                # r3
    vmovapd     xmm5, xmm0
    vfmsub213sd xmm5, xmm2, xmm7
    vfmadd231sd xmm5, xmm0, xmm3
    vfmadd231sd xmm5, xmm1, xmm2
    vmulsd      xmm5, xmm5, [rip + .Ls3]
    vfmadd231sd xmm5, xmm7, xmm8
    vaddsd      xmm5, xmm1, xmm5                # s_raw_lo
    vaddsd      xmm10, xmm0, xmm5               # s_hi
    vsubsd      xmm11, xmm0, xmm10
    vaddsd      xmm11, xmm11, xmm5              # s_lo

    vmovsd      xmm14, [rip + .Lnhalf]
    vmovsd      xmm15, [rip + .Lone]
    vmulsd      xmm2, xmm2, xmm14
    vmulsd      xmm3, xmm3, xmm14
    vaddsd      xmm7, xmm15, xmm2
    vsubsd      xmm5, xmm15, xmm7
    vaddsd      xmm5, xmm5, xmm2
    vaddsd      xmm5, xmm5, xmm3
    vmulsd      xmm4, xmm4, xmm4
    vfmadd231sd xmm5, xmm4, xmm9
    vaddsd      xmm12, xmm7, xmm5               # c_hi
    vsubsd      xmm13, xmm7, xmm12
    vaddsd      xmm13, xmm13, xmm5              # c_lo

    test        r9, 1
    jnz         .Lsc_odd
    vmovapd     xmm0, xmm10
    vmovapd     xmm1, xmm11
    vmovapd     xmm2, xmm12
    vmovapd     xmm3, xmm13
    jmp         .Lsc_div
.Lsc_odd:
    vxorpd      xmm0, xmm12, [rip + .Lsign_bit]
    vxorpd      xmm1, xmm13, [rip + .Lsign_bit]
    vmovapd     xmm2, xmm10
    vmovapd     xmm3, xmm11
.Lsc_div:
    vdivsd      xmm4, xmm15, xmm2
    vmulsd      xmm5, xmm0, xmm4
    vfnmadd231sd xmm0, xmm5, xmm2
    vfnmadd231sd xmm1, xmm5, xmm3
    vaddsd      xmm0, xmm0, xmm1
    vfmadd231sd xmm5, xmm0, xmm4
    vmovapd     xmm0, xmm5
    jmp         r11

.section .rodata
.p2align 5
.Labs_mask:    .quad 0x7fffffffffffffff, 0x7fffffffffffffff, 0x7fffffffffffffff, 0x7fffffffffffffff
.Lsign_bit:    .quad 0x8000000000000000, 0x8000000000000000, 0x8000000000000000, 0x8000000000000000
.Llo_bound:    .quad 0x3370000000000000, 0x3370000000000000, 0x3370000000000000, 0x3370000000000000
.Lhi_bound_m1: .quad 0x412fffffffffffff, 0x412fffffffffffff, 0x412fffffffffffff, 0x412fffffffffffff
.Lmagic:       .quad 0x4338000000000000, 0x4338000000000000, 0x4338000000000000, 0x4338000000000000
.Linv_pi2:     .quad 0x3fe45f306dc9c883, 0x3fe45f306dc9c883, 0x3fe45f306dc9c883, 0x3fe45f306dc9c883
.Lpi2_1:       .quad 0x3ff921fb54400000, 0x3ff921fb54400000, 0x3ff921fb54400000, 0x3ff921fb54400000
.Lpi2_2:       .quad 0x3dd0b4611a600000, 0x3dd0b4611a600000, 0x3dd0b4611a600000, 0x3dd0b4611a600000
.Lpi2_3:       .quad 0x3ba3198a2e037073, 0x3ba3198a2e037073, 0x3ba3198a2e037073, 0x3ba3198a2e037073
.Lnhalf:       .quad 0xbfe0000000000000, 0xbfe0000000000000, 0xbfe0000000000000, 0xbfe0000000000000
.Lone:         .quad 0x3ff0000000000000, 0x3ff0000000000000, 0x3ff0000000000000, 0x3ff0000000000000
.Ls3:          .quad 0xbfc5555555555555, 0xbfc5555555555555, 0xbfc5555555555555, 0xbfc5555555555555
.Ls5:          .quad 0x3f81111111111110, 0x3f81111111111110, 0x3f81111111111110, 0x3f81111111111110
.Ls7:          .quad 0xbf2a01a01a019938, 0xbf2a01a01a019938, 0xbf2a01a01a019938, 0xbf2a01a01a019938
.Ls9:          .quad 0x3ec71de3a5460a17, 0x3ec71de3a5460a17, 0x3ec71de3a5460a17, 0x3ec71de3a5460a17
.Ls11:         .quad 0xbe5ae645412d7c83, 0xbe5ae645412d7c83, 0xbe5ae645412d7c83, 0xbe5ae645412d7c83
.Ls13:         .quad 0x3de61217f18c2927, 0x3de61217f18c2927, 0x3de61217f18c2927, 0x3de61217f18c2927
.Ls15:         .quad 0xbd6ab17db2f2454b, 0xbd6ab17db2f2454b, 0xbd6ab17db2f2454b, 0xbd6ab17db2f2454b
.Lc4:          .quad 0x3fa5555555555555, 0x3fa5555555555555, 0x3fa5555555555555, 0x3fa5555555555555
.Lc6:          .quad 0xbf56c16c16c16c16, 0xbf56c16c16c16c16, 0xbf56c16c16c16c16, 0xbf56c16c16c16c16
.Lc8:          .quad 0x3efa01a01a019d0b, 0x3efa01a01a019d0b, 0x3efa01a01a019d0b, 0x3efa01a01a019d0b
.Lc10:         .quad 0xbe927e4fb7712db0, 0xbe927e4fb7712db0, 0xbe927e4fb7712db0, 0xbe927e4fb7712db0
.Lc12:         .quad 0x3e21eed8deb9f073, 0x3e21eed8deb9f073, 0x3e21eed8deb9f073, 0x3e21eed8deb9f073
.Lc14:         .quad 0xbda9394ba17742b1, 0xbda9394ba17742b1, 0xbda9394ba17742b1, 0xbda9394ba17742b1
.Lc16:         .quad 0x3d2ab7860bd01707, 0x3d2ab7860bd01707, 0x3d2ab7860bd01707, 0x3d2ab7860bd01707
.Lpi2_hi:      .quad 0x3ff921fb54442d18
.Lpi2_lo:      .quad 0x3c91a62633145c07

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
