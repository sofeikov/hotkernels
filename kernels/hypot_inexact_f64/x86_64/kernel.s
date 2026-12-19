.intel_syntax noprefix
# void hypot_inexact_f64(const double *x, const double *y, double *out, size_t n);
#
# rdi = x, rsi = y, rdx = out, rcx = n. out[i] = hypot(x[i], y[i]) within 1 ULP.
#
# Clean-room IEEE-754 double-precision hypot with zero division on the fast
# path: compensated TwoProd + FastTwoSum gives s + s_lo to <= 0.5 ulp of
# u^2 + v^2, so vsqrtpd(s + s_lo) is guaranteed <= 1.0 ULP everywhere.
# Out may alias x or y exactly.

.text
.globl hypot_inexact_f64
.type hypot_inexact_f64, @function
.p2align 4
hypot_inexact_f64:
    vmovapd ymm15, [rip + .Labs_mask]
    vmovdqa ymm14, [rip + .Llo_b]
    vmovdqa ymm13, [rip + .Lhi_b_m1]
    vmovdqa ymm12, [rip + .Lmax_diff]
    vpxor   ymm11, ymm11, ymm11

    cmp     rcx, 4
    jb      .Ltail

.p2align 4
.Lvec4:
    vmovupd ymm0, [rdi]                 # x
    vmovupd ymm1, [rsi]                 # y
    vandpd  ymm0, ymm0, ymm15           # ax
    vandpd  ymm1, ymm1, ymm15           # ay

    # Bit 63 is 0, so signed vpcmpgtq is unsigned > (NaN > finite).
    vpcmpgtq ymm4, ymm1, ymm0           # swap = (ay > ax)
    vblendvpd ymm2, ymm0, ymm1, ymm4    # u = max(ax, ay)
    vblendvpd ymm3, ymm1, ymm0, ymm4    # v = min(ax, ay)

    # Domain check: (u != 0 && u < LO_B) || u >= HI_B
    vpcmpgtq ymm5, ymm2, ymm11          # u != 0
    vpcmpgtq ymm6, ymm14, ymm2          # LO_B > u
    vpand    ymm5, ymm5, ymm6
    vpcmpgtq ymm6, ymm2, ymm13          # u >= HI_B (incl inf, NaN)
    vpor     ymm5, ymm5, ymm6
    vptest   ymm5, ymm5
    jnz      .Lvec4_slow

    # Mask tiny v -> 0 when (u - v) >= 30 << 52
    vpsubq   ymm5, ymm2, ymm3
    vpcmpgtq ymm5, ymm5, ymm12          # (u - v) > 30<<52 - 1
    vandnpd  ymm3, ymm5, ymm3           # v

    # TwoProd(u, u) and TwoProd(v, v)
    vmulpd      ymm0, ymm2, ymm2        # u2
    vfmsub213pd ymm2, ymm2, ymm0        # u2_lo = u*u - u2
    vmulpd      ymm1, ymm3, ymm3        # v2
    vfmsub213pd ymm3, ymm3, ymm1        # v2_lo = v*v - v2

    # FastTwoSum(u2, v2) + (u2_lo + v2_lo)
    vaddpd  ymm4, ymm0, ymm1            # s
    vsubpd  ymm0, ymm0, ymm4            # u2 - s
    vaddpd  ymm0, ymm0, ymm1            # (u2 - s) + v2
    vaddpd  ymm2, ymm2, ymm3            # u2_lo + v2_lo
    vaddpd  ymm0, ymm0, ymm2            # s_lo
    vaddpd  ymm4, ymm4, ymm0            # s + s_lo
    vsqrtpd ymm0, ymm4

    vmovupd [rdx], ymm0
    add     rdi, 32
    add     rsi, 32
    add     rdx, 32
    sub     rcx, 4
    cmp     rcx, 4
    jae     .Lvec4
    jmp     .Ltail

.Lvec4_slow:
    mov     r8d, 4
.Lvec4_slow_loop:
    vmovsd  xmm0, [rdi]
    vmovsd  xmm1, [rsi]
    lea     r11, [rip + .Lvec4_slow_ret]
    jmp     .Lscalar
.Lvec4_slow_ret:
    vmovsd  [rdx], xmm0
    add     rdi, 8
    add     rsi, 8
    add     rdx, 8
    dec     r8d
    jnz     .Lvec4_slow_loop
    sub     rcx, 4
    cmp     rcx, 4
    jae     .Lvec4

.Ltail:
    test    rcx, rcx
    jz      .Ldone
.Ltail_loop:
    vmovsd  xmm0, [rdi]
    vmovsd  xmm1, [rsi]
    lea     r11, [rip + .Ltail_ret]
    jmp     .Lscalar
.Ltail_ret:
    vmovsd  [rdx], xmm0
    add     rdi, 8
    add     rsi, 8
    add     rdx, 8
    dec     rcx
    jnz     .Ltail_loop

.Ldone:
    vzeroupper
    ret

# Scalar fallback: xmm0 = x, xmm1 = y, returns in xmm0, jumps to r11.
.Lscalar:
    vmovq   rax, xmm0
    vmovq   r9, xmm1
    movabs  r10, 0x7fffffffffffffff
    and     rax, r10                    # ax
    and     r9, r10                     # ay
    movabs  r10, 0x7ff0000000000000

    # 1. Check sNaN FIRST (even if the other arg is inf -> qNaN + FE_INVALID).
    cmp     rax, r10
    jbe     .Ls_chk_y_snan
    bt      rax, 51
    jnc     .Ls_nan
.Ls_chk_y_snan:
    cmp     r9, r10
    jbe     .Ls_chk_inf
    bt      r9, 51
    jnc     .Ls_nan

.Ls_chk_inf:
    # 2. Check +-inf (+inf, no flags, even if the other is qNaN).
    cmp     rax, r10
    je      .Ls_inf
    cmp     r9, r10
    je      .Ls_inf

    # 3. Check qNaN (qNaN, no flags).
    cmp     rax, r10
    ja      .Ls_nan
    cmp     r9, r10
    ja      .Ls_nan

    # Order u >= v
    cmp     rax, r9
    jae     .Ls_ordered
    xchg    rax, r9
.Ls_ordered:
    # 4. v == 0 -> return u (preserves +0.0 and subnormal u without flags).
    test    r9, r9
    jz      .Ls_ret_u

    vmovq   xmm0, rax                   # u
    vmovq   xmm1, r9                    # v
    movabs  r10, 0x5c10000000000000     # 2^450
    cmp     rax, r10
    jae     .Ls_scale_dn
    movabs  r10, 0x23d0000000000000     # 2^-450
    cmp     rax, r10
    jb      .Ls_scale_up
    vmovsd  xmm6, [rip + .Lone]
    jmp     .Ls_compute

.Ls_scale_dn:
    vmovsd  xmm6, [rip + .Ls_dn]
    vmulsd  xmm0, xmm0, xmm6
    vmulsd  xmm1, xmm1, xmm6
    vmovsd  xmm6, [rip + .Ls_up]
    jmp     .Ls_compute

.Ls_scale_up:
    vmovsd  xmm6, [rip + .Ls_up]
    vmulsd  xmm0, xmm0, xmm6
    vmulsd  xmm1, xmm1, xmm6
    vmovsd  xmm6, [rip + .Ls_dn]

.Ls_compute:
    vmovq   rax, xmm0
    vmovq   r9, xmm1
    sub     rax, r9
    movabs  r10, 0x01e0000000000000
    cmp     rax, r10
    jae     .Ls_ret_u_scaled

    vmulsd      xmm2, xmm0, xmm0        # u2
    vfmsub213sd xmm0, xmm0, xmm2        # u2_lo
    vmulsd      xmm3, xmm1, xmm1        # v2
    vfmsub213sd xmm1, xmm1, xmm3        # v2_lo
    vaddsd      xmm4, xmm2, xmm3        # s
    vsubsd      xmm2, xmm2, xmm4
    vaddsd      xmm2, xmm2, xmm3
    vaddsd      xmm0, xmm0, xmm1
    vaddsd      xmm2, xmm2, xmm0            # s_lo
    vaddsd      xmm0, xmm4, xmm2            # s + s_lo
    vsqrtsd     xmm0, xmm0, xmm0            # r
    vfnmadd231sd xmm4, xmm0, xmm0           # s - r*r
    vaddsd      xmm4, xmm4, xmm2            # e = (s - r*r) + s_lo
    vaddsd      xmm2, xmm0, xmm0            # 2*r
    vdivsd      xmm4, xmm4, xmm2            # e / (2*r)
    vaddsd      xmm0, xmm0, xmm4            # r + e / (2*r)
    vmulsd      xmm0, xmm0, xmm6
    jmp         r11

.Ls_ret_u_scaled:
    vmulsd  xmm0, xmm0, xmm6
    jmp     r11

.Ls_ret_u:
    vmovq   xmm0, rax
    jmp     r11

.Ls_inf:
    vmovq   xmm0, r10
    jmp     r11

.Ls_nan:
    vaddsd  xmm0, xmm0, xmm1
    jmp     r11

.section .rodata
.p2align 5
.Labs_mask:
    .quad 0x7fffffffffffffff, 0x7fffffffffffffff, 0x7fffffffffffffff, 0x7fffffffffffffff
.Llo_b:
    .quad 0x23d0000000000000, 0x23d0000000000000, 0x23d0000000000000, 0x23d0000000000000
.Lhi_b_m1:
    .quad 0x5c0fffffffffffff, 0x5c0fffffffffffff, 0x5c0fffffffffffff, 0x5c0fffffffffffff
.Lmax_diff:
    .quad 0x01dfffffffffffff, 0x01dfffffffffffff, 0x01dfffffffffffff, 0x01dfffffffffffff
.Ls_dn:
    .quad 0x1a70000000000000
.Ls_up:
    .quad 0x6570000000000000
.Lone:
    .quad 0x3ff0000000000000

.section .note.GNU-stack,"",@progbits
