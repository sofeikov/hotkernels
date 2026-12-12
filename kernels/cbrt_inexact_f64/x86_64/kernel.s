.intel_syntax noprefix
# void cbrt_inexact_f64(const double *x, double *out, size_t n);
#
# rdi = x, rsi = out, rdx = n. out[i] = cbrt(x[i]) within 1 ULP.
#
# Clean-room IEEE-754 double-precision cube root with no lookup table and no
# dependency on any C library. For normal nonzero x:
#   e = biased exponent of |x| in [1, 2046]
#   u = e + 2046, q = (u * 0x5556) >> 16 == u / 3 (via vpmulhuw), rem = u - 3*q
#   m = |x| normalized to [1, 2), m_scaled = m * 2^rem in [1, 8)
#   y0 = P_5(m) (2-way Horner), y = y0 * 2^(rem/3)
#   One TwoProd-residual Halley step -> < 0.501 ULP
#   out = copysign(y1 * 2^(q - 1023), x)
#
# Processes 4 elements (1 AVX2 vector) per iteration, loading ahead of stores
# when possible (8 elements would spill constants; 4 elements keeps all work in
# ymm0..ymm15 with zero stack spills). Subnormals, zeros, infinities and NaNs
# route to .Lscalar.

.text
.globl cbrt_inexact_f64
.type cbrt_inexact_f64, @function
.p2align 4
cbrt_inexact_f64:
    vbroadcastsd ymm15, [rip + .Lsign_bit]
    vbroadcastsd ymm14, [rip + .Lmin_norm]
    vbroadcastsd ymm13, [rip + .Lmax_norm]
    vbroadcastsd ymm12, [rip + .Lmant_mask]
    vbroadcastsd ymm11, [rip + .Lexp_one]

    cmp     rdx, 4
    jb      .Ltail

.p2align 4
.Lvec4:
    vmovupd ymm0, [rdi]                 # x

    vandnpd ymm1, ymm15, ymm0           # ax = |x|
    # Check normal nonzero: ax >= MIN_NORM and ax <= MAX_NORM (bit 63 is 0 -> signed == unsigned).
    vpcmpgtq ymm2, ymm14, ymm1          # ax < MIN_NORM (0 or subnormal)
    vpcmpgtq ymm3, ymm1, ymm13          # ax > MAX_NORM (inf or NaN)
    vpor    ymm2, ymm2, ymm3
    vptest  ymm2, ymm2
    jnz     .Lvec4_slow

    vandpd  ymm0, ymm0, ymm15           # sign

    # e = ax >> 52; u = e + 2046; q = vpmulhuw(u, 0x5556); rem = u - 3*q.
    vpsrlq  ymm2, ymm1, 52              # e in [1, 2046]
    vpaddq  ymm2, ymm2, [rip + .Lu_bias_v]
    vpmulhuw ymm3, ymm2, [rip + .Ldiv3_v] # q in [682, 1364]
    vpsllq  ymm4, ymm3, 1               # 2*q
    vpaddq  ymm4, ymm4, ymm3            # 3*q
    vpsubq  ymm2, ymm2, ymm4            # rem in {0, 1, 2}

    # exp_delta = (q - 1023) << 52 in ymm3.
    vpsubq  ymm3, ymm3, [rip + .Lexp_bias_v]
    vpsllq  ymm3, ymm3, 52

    # m in [1, 2) in ymm1, m_scaled = m * 2^rem in ymm4.
    vpand   ymm1, ymm1, ymm12
    vpor    ymm1, ymm1, ymm11           # m
    vpsllq  ymm5, ymm2, 52
    vpaddq  ymm4, ymm1, ymm5            # m_scaled

    # Select scale in {1.0, cbrt(2), cbrt(4)} by rem.
    vpcmpeqq ymm5, ymm2, [rip + .Lint1_v]
    vpcmpeqq ymm6, ymm2, [rip + .Lint2_v]
    vblendvpd ymm7, ymm11, [rip + .Lcbrt2_v], ymm5
    vblendvpd ymm7, ymm7,  [rip + .Lcbrt4_v], ymm6  # scale

    # Degree-5 2-way Horner on m in [1, 2).
    vmulpd  ymm2, ymm1, ymm1            # m2
    vmovapd ymm5, [rip + .Lc4_v]
    vmovapd ymm6, [rip + .Lc5_v]
    vfmadd213pd ymm5, ymm2, [rip + .Lc2_v]
    vfmadd213pd ymm6, ymm2, [rip + .Lc3_v]
    vfmadd213pd ymm5, ymm2, [rip + .Lc0_v]
    vfmadd213pd ymm6, ymm2, [rip + .Lc1_v]
    vfmadd231pd ymm5, ymm6, ymm1        # y0
    vmulpd  ymm1, ymm5, ymm7            # y = y0 * scale

    # TwoProd Halley step:
    #   y2_hi = y*y, y2_lo = fma(y, y, -y2_hi)
    #   t = y2_hi * y
    #   r = fma(y2_hi, y, -m_scaled) + y2_lo * y
    #   denom = fma(2.0, t, m_scaled)
    #   y1 = fnmadd(y, r / denom, y)
    vmulpd  ymm2, ymm1, ymm1            # y2_hi
    vmovapd ymm5, ymm1
    vfmsub213pd ymm5, ymm1, ymm2        # y2_lo = y*y - y2_hi
    vmulpd  ymm6, ymm2, ymm1            # t = y2_hi * y
    vmovapd ymm7, ymm2
    vfmsub213pd ymm7, ymm1, ymm4        # fma(y2_hi, y, -m_scaled)
    vfmadd231pd ymm7, ymm5, ymm1        # r
    vfmadd231pd ymm4, ymm6, [rip + .Ltwo_v] # denom = m_scaled + 2*t
    vdivpd  ymm7, ymm7, ymm4            # r / denom
    vfnmadd231pd ymm1, ymm1, ymm7       # y1 = y - y*(r/denom)

    # Apply exponent shift and restore sign.
    vpaddq  ymm1, ymm1, ymm3
    vorpd   ymm1, ymm1, ymm0

    vmovupd [rsi], ymm1
    add     rdi, 32
    add     rsi, 32
    sub     rdx, 4
    cmp     rdx, 4
    jae     .Lvec4
    jmp     .Ltail

.Lvec4_slow:
    mov     r8d, 4
.Lvec4_slow_loop:
    vmovsd  xmm0, [rdi]
    lea     r10, [rip + .Lvec4_slow_ret]
    jmp     .Lscalar
.Lvec4_slow_ret:
    vmovsd  [rsi], xmm0
    add     rdi, 8
    add     rsi, 8
    dec     r8d
    jnz     .Lvec4_slow_loop
    vbroadcastsd ymm15, [rip + .Lsign_bit]
    vbroadcastsd ymm14, [rip + .Lmin_norm]
    vbroadcastsd ymm13, [rip + .Lmax_norm]
    vbroadcastsd ymm12, [rip + .Lmant_mask]
    vbroadcastsd ymm11, [rip + .Lexp_one]
    sub     rdx, 4
    cmp     rdx, 4
    jae     .Lvec4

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
# Scalar fallback: xmm0 = x -> xmm0 = cbrt(x), returns via r10.
# Preserves rdi, rsi, rdx, r8.
# ---------------------------------------------------------------------------
.Lscalar:
    vmovq   rax, xmm0
    mov     rcx, rax
    mov     r9, 0x7fffffffffffffff
    and     rcx, r9
    test    rcx, rcx
    jz      .Lsc_ret                    # +/-0.0 -> +/-0.0
    mov     r11, 0x7ff0000000000000
    cmp     rcx, r11
    jae     .Lsc_inf_nan

    mov     r9, 0x8000000000000000
    and     rax, r9                     # sign bit in rax
    xor     r11d, r11d                  # extra exponent shift (0 or -18)
    mov     r9, rcx
    shr     r9, 52
    test    r9, r9
    jnz     .Lsc_normal

    # Subnormal: scale by 2^54 to normalize, subtract 18 from final exponent.
    vmovq   xmm0, rcx
    vmulsd  xmm0, xmm0, [rip + .Ltwo54]
    vmovq   rcx, xmm0
    mov     r9, rcx
    shr     r9, 52
    mov     r11, -18

.Lsc_normal:
    # Save sign in xmm8; u = e + 2046; q = (u * 0x5556) >> 16; rem = u - 3*q.
    vmovq   xmm8, rax
    add     r9, 2046                    # u
    mov     rax, r9
    imul    rax, rax, 0x5556
    shr     rax, 16                     # q
    sub     r9, rax
    sub     r9, rax
    sub     r9, rax                     # rem = u - 3*q in {0, 1, 2}

    sub     rax, 1023
    add     rax, r11                    # q - 1023 (+ -18 if subnormal)
    shl     rax, 52                     # exp_delta

    mov     r11, 0x000fffffffffffff
    and     rcx, r11
    mov     r11, 0x3ff0000000000000
    or      rcx, r11                    # m bits
    vmovq   xmm0, rcx                   # m in [1, 2)
    mov     r11, r9
    shl     r11, 52
    add     rcx, r11                    # m_scaled bits
    vmovq   xmm1, rcx                   # m_scaled in [1, 8)

    vmovsd  xmm2, [rip + .Lc5]
    vfmadd213sd xmm2, xmm0, [rip + .Lc4]
    vfmadd213sd xmm2, xmm0, [rip + .Lc3]
    vfmadd213sd xmm2, xmm0, [rip + .Lc2]
    vfmadd213sd xmm2, xmm0, [rip + .Lc1]
    vfmadd213sd xmm2, xmm0, [rip + .Lc0]

    test    r9, r9
    jz      .Lsc_halley
    cmp     r9, 1
    jne     .Lsc_rem2
    vmulsd  xmm2, xmm2, [rip + .Lcbrt2]
    jmp     .Lsc_halley
.Lsc_rem2:
    vmulsd  xmm2, xmm2, [rip + .Lcbrt4]

.Lsc_halley:
    vmulsd  xmm3, xmm2, xmm2            # y2_hi
    vmovapd xmm4, xmm2
    vfmsub213sd xmm4, xmm2, xmm3        # y2_lo = y*y - y2_hi
    vmulsd  xmm5, xmm3, xmm2            # t = y2_hi * y
    vmovapd xmm6, xmm3
    vfmsub213sd xmm6, xmm2, xmm1        # fma(y2_hi, y, -m_scaled)
    vfmadd231sd xmm6, xmm4, xmm2        # r
    vfmadd231sd xmm1, xmm5, [rip + .Ltwo] # denom = m_scaled + 2*t
    vdivsd  xmm6, xmm6, xmm1
    vfnmadd231sd xmm2, xmm2, xmm6       # y1 = y - y*(r/denom)

    vmovq   rcx, xmm2
    add     rcx, rax
    vmovq   rax, xmm8
    or      rcx, rax
    vmovq   xmm0, rcx
    jmp     r10

.Lsc_inf_nan:
    je      .Lsc_ret                    # +/-inf -> +/-inf
    vaddsd  xmm0, xmm0, xmm0            # quiet sNaN + FE_INVALID
.Lsc_ret:
    jmp     r10

# ---------------------------------------------------------------------------
# Read-only constants.
# ---------------------------------------------------------------------------
.section .rodata
.p2align 5
.Lu_bias_v:   .quad 2046, 2046, 2046, 2046
.Ldiv3_v:     .word 0x5556, 0, 0, 0, 0x5556, 0, 0, 0, 0x5556, 0, 0, 0, 0x5556, 0, 0, 0
.Lexp_bias_v: .quad 1023, 1023, 1023, 1023
.Lint1_v:     .quad 1, 1, 1, 1
.Lint2_v:     .quad 2, 2, 2, 2
.Lcbrt2_v:    .quad 0x3ff428a2f98d728b, 0x3ff428a2f98d728b, 0x3ff428a2f98d728b, 0x3ff428a2f98d728b
.Lcbrt4_v:    .quad 0x3ff965fea53d6e3c, 0x3ff965fea53d6e3c, 0x3ff965fea53d6e3c, 0x3ff965fea53d6e3c
.Lc0_v:       .quad 0x3fde5e3e8e50e0f4, 0x3fde5e3e8e50e0f4, 0x3fde5e3e8e50e0f4, 0x3fde5e3e8e50e0f4
.Lc1_v:       .quad 0x3feab0380525f8d3, 0x3feab0380525f8d3, 0x3feab0380525f8d3, 0x3feab0380525f8d3
.Lc2_v:       .quad 0xbfdda90205e97180, 0xbfdda90205e97180, 0xbfdda90205e97180, 0xbfdda90205e97180
.Lc3_v:       .quad 0x3fc97245c6326726, 0x3fc97245c6326726, 0x3fc97245c6326726, 0x3fc97245c6326726
.Lc4_v:       .quad 0xbfa91bbff1b4cf47, 0xbfa91bbff1b4cf47, 0xbfa91bbff1b4cf47, 0xbfa91bbff1b4cf47
.Lc5_v:       .quad 0x3f752bc637b8128e, 0x3f752bc637b8128e, 0x3f752bc637b8128e, 0x3f752bc637b8128e
.Ltwo_v:      .quad 0x4000000000000000, 0x4000000000000000, 0x4000000000000000, 0x4000000000000000
.p2align 3
.Lsign_bit:   .quad 0x8000000000000000
.Lmin_norm:   .quad 0x0010000000000000
.Lmax_norm:   .quad 0x7fefffffffffffff
.Lmant_mask:  .quad 0x000fffffffffffff
.Lexp_one:    .quad 0x3ff0000000000000
.Lcbrt2:      .quad 0x3ff428a2f98d728b
.Lcbrt4:      .quad 0x3ff965fea53d6e3c
.Lc0:         .quad 0x3fde5e3e8e50e0f4
.Lc1:         .quad 0x3feab0380525f8d3
.Lc2:         .quad 0xbfdda90205e97180
.Lc3:         .quad 0x3fc97245c6326726
.Lc4:         .quad 0xbfa91bbff1b4cf47
.Lc5:         .quad 0x3f752bc637b8128e
.Ltwo:        .quad 0x4000000000000000
.Ltwo54:      .quad 0x4350000000000000

.section .note.GNU-stack,"",@progbits
