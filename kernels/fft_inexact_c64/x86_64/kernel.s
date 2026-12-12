.intel_syntax noprefix
# fft_inexact_c64 — x86-64 AVX2+FMA (x86-64-v3) single-precision FFT kernel
#
# Prototype:
#   size_t fft_inexact_c64(
#       const float _Complex *x,       # rdi: read-only input, n complex64
#       const float _Complex *tw,      # rsi: read-only stage-packed twiddles, n complex64
#       float _Complex *out,           # rdx: output buffer, n complex64
#       float _Complex *scratch,       # rcx: working buffer, n complex64
#       size_t n,                      # r8:  power-of-two length >= 1
#       int64_t direction,             # r9:  < 0 forward FFT, > 0 inverse FFT
#       float scale                    # xmm0: real output scale factor
#   );
#
# Algorithm:
#   Out-of-place auto-sorting Stockham radix-4 FFT with trailing radix-2 stage
#   when log2(n) is odd. Processes 4 interleaved complex64 elements per YMM
#   register (`[r0, i0, r1, i1, r2, i2, r3, i3]`), using `vmovsldup`/`vmovshdup`
#   + `vpermilps` + `vmulps` + `vfmaddsub231ps` for complex multiply and
#   `vpermilps(..., 0xB1)` + `vxorps` for `-i` rotation.
#   Stage 0 checks IEEE-754 float32 exponent bits via integer AVX2
#   (`vpand` + `vpmaxud`) without touching FP flags; any component with biased
#   exponent >= 0xE0 (|v| >= 2^97, inf, or any NaN) returns HK_KERNEL_DECLINED (-1).
#
# Runs vzeroupper before every ret that executes after touching ymm registers.
# Uses only x86-64-v3 instructions. No external calls, no writable data.

.section .rodata
.p2align 5
.Lconst_abs_f32:
    .long 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF
    .long 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF
.Lconst_conj_f32:
    .long 0x00000000, 0x80000000, 0x00000000, 0x80000000
    .long 0x00000000, 0x80000000, 0x00000000, 0x80000000

.text
.globl fft_inexact_c64
.type fft_inexact_c64, @function
.p2align 4

fft_inexact_c64:
    cmp     r8, 4
    ja      .Llarge_entry
    cmp     r8, 1
    je      .Ln1
    cmp     r8, 2
    je      .Ln2
    jmp     .Ln4

# ---- n == 1 ---------------------------------------------------------------
.Ln1:
    mov     eax, [rdi]
    mov     r10d, [rdi + 4]
    and     eax, 0x7FFFFFFF
    cmp     eax, 0x70000000
    jae     .Ldecline_nosave
    and     r10d, 0x7FFFFFFF
    cmp     r10d, 0x70000000
    jae     .Ldecline_nosave
    vbroadcastss xmm0, xmm0
    vmovsd  xmm1, QWORD PTR [rdi]
    vmulps  xmm1, xmm1, xmm0
    vmovsd  QWORD PTR [rdx], xmm1
    xor     eax, eax
    ret

# ---- n == 2 ---------------------------------------------------------------
.Ln2:
    vmovups xmm1, [rdi]                 # 2 complex64 = 16 bytes
    vpand   xmm2, xmm1, [rip + .Lconst_abs_f32]
    vpshufd xmm3, xmm2, 0x4E
    vpmaxud xmm2, xmm2, xmm3
    vpshufd xmm3, xmm2, 0xB1
    vpmaxud xmm2, xmm2, xmm3
    vmovd   eax, xmm2
    cmp     eax, 0x70000000
    jae     .Ldecline_nosave
    vbroadcastss xmm0, xmm0
    vmovhlps xmm2, xmm1, xmm1           # [b_r, b_i, ...]
    vaddps  xmm3, xmm1, xmm2
    vsubps  xmm4, xmm1, xmm2
    vmulps  xmm3, xmm3, xmm0
    vmulps  xmm4, xmm4, xmm0
    vmovsd  QWORD PTR [rdx], xmm3
    vmovsd  QWORD PTR [rdx + 8], xmm4
    xor     eax, eax
    ret

# ---- n == 4 ---------------------------------------------------------------
.Ln4:
    vmovups ymm1, [rdi]                 # [a, b, c, d] = 32 bytes
    vpand   ymm2, ymm1, [rip + .Lconst_abs_f32]
    vextracti128 xmm3, ymm2, 1
    vpmaxud xmm2, xmm2, xmm3
    vpshufd xmm3, xmm2, 0x4E
    vpmaxud xmm2, xmm2, xmm3
    vpshufd xmm3, xmm2, 0xB1
    vpmaxud xmm2, xmm2, xmm3
    vmovd   eax, xmm2
    cmp     eax, 0x70000000
    jae     .Ldecline_nosave_vzu

    vmovaps ymm6, [rip + .Lconst_conj_f32]
    vbroadcastss ymm7, xmm0
    test    r9, r9
    jle     .Ln4_fwd
    vxorps  ymm1, ymm1, ymm6
    vxorps  ymm7, ymm7, ymm6            # [scale, -scale, ...]
.Ln4_fwd:
    vextractf128 xmm2, ymm1, 1          # [c, d]
    vaddps  xmm3, xmm1, xmm2            # [t0, t2]
    vsubps  xmm4, xmm1, xmm2            # [t1, t3]
    vmovhlps xmm5, xmm3, xmm3           # t2
    vmovhlps xmm8, xmm4, xmm4           # t3
    vaddps  xmm9, xmm3, xmm5            # y0
    vsubps  xmm10, xmm3, xmm5           # y2
    vpermilps xmm8, xmm8, 0xB1          # [t3_i, t3_r, ...]
    vxorps  xmm8, xmm8, xmm6            # -i * t3
    vaddps  xmm11, xmm4, xmm8           # y1
    vsubps  xmm12, xmm4, xmm8           # y3
    vmovlhps xmm9, xmm9, xmm11          # [y0, y1]
    vmovlhps xmm10, xmm10, xmm12        # [y2, y3]
    vinsertf128 ymm9, ymm9, xmm10, 1    # [y0, y1, y2, y3]
    vmulps  ymm9, ymm9, ymm7
    vmovups [rdx], ymm9
    xor     eax, eax
    vzeroupper
    ret

.Ldecline_nosave_vzu:
    vzeroupper
.Ldecline_nosave:
    mov     rax, -1
    ret

# ---- n >= 8 ---------------------------------------------------------------
.Llarge_entry:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 72

    mov     [rsp + 8], r8               # n
    mov     [rsp + 32], rsi             # twp
    xor     eax, eax
    test    r9, r9
    setg    al
    mov     [rsp + 0], rax              # inv

    vmovaps ymm15, [rip + .Lconst_conj_f32]
    vbroadcastss ymm14, xmm0
    test    rax, rax
    jz      .Lscale_ready
    vxorps  ymm14, ymm14, ymm15
.Lscale_ready:

    tzcnt   r10, r8
    inc     r10
    shr     r10, 1
    test    r10, 1
    mov     r11, rcx
    mov     r12, rdx
    cmovnz  r11, rdx                    # dst
    cmovnz  r12, rcx                    # other
    mov     [rsp + 24], r11
    mov     [rsp + 16], r12

    vmovdqa ymm12, [rip + .Lconst_abs_f32]
    vpxor   ymm13, ymm13, ymm13
    vpxor   ymm11, ymm11, ymm11
    test    rax, rax
    jz      .Lstage0_conj_ready
    vmovaps ymm11, ymm15
.Lstage0_conj_ready:

    cmp     r8, 8
    je      .Ln8_stage0

    # ---- Stage 0 for n >= 16 (q0 >= 4, 4 butterflies per iter) ------------
    mov     r10, r8
    shr     r10, 2                      # q0 = n / 4
    mov     r12, r10
    shl     r12, 3                      # q0_bytes = q0 * 8
    mov     r13, rdi
    lea     r14, [r13 + r12]
    lea     r15, [r14 + r12]
    lea     rbx, [r15 + r12]
    mov     rbp, r11
    shr     r10, 2                      # q0 / 4 >= 1

.p2align 4
.Lstage0_loop:
    vmovups ymm0, [r13]
    vmovups ymm1, [r14]
    vmovups ymm2, [r15]
    vmovups ymm3, [rbx]

    vpand   ymm4, ymm0, ymm12
    vpand   ymm5, ymm1, ymm12
    vpand   ymm6, ymm2, ymm12
    vpand   ymm7, ymm3, ymm12
    vpmaxud ymm4, ymm4, ymm5
    vpmaxud ymm6, ymm6, ymm7
    vpmaxud ymm4, ymm4, ymm6
    vpmaxud ymm13, ymm13, ymm4

    vxorps  ymm0, ymm0, ymm11
    vxorps  ymm1, ymm1, ymm11
    vxorps  ymm2, ymm2, ymm11
    vxorps  ymm3, ymm3, ymm11

    vaddps  ymm4, ymm0, ymm2            # t0
    vsubps  ymm5, ymm0, ymm2            # t1
    vaddps  ymm6, ymm1, ymm3            # t2
    vsubps  ymm7, ymm1, ymm3            # t3

    vaddps  ymm0, ymm4, ymm6            # y0
    vsubps  ymm2, ymm4, ymm6            # y2
    vpermilps ymm7, ymm7, 0xB1
    vxorps  ymm7, ymm7, ymm15           # -i * t3
    vaddps  ymm1, ymm5, ymm7            # y1
    vsubps  ymm3, ymm5, ymm7            # y3

    # 4x4 transpose of 64-bit complex64 elements (y0..y3) -> 4 ymm stores (128B).
    vunpcklpd ymm4, ymm0, ymm1
    vunpckhpd ymm5, ymm0, ymm1
    vunpcklpd ymm6, ymm2, ymm3
    vunpckhpd ymm7, ymm2, ymm3
    vperm2f128 ymm0, ymm4, ymm6, 0x20
    vperm2f128 ymm1, ymm5, ymm7, 0x20
    vperm2f128 ymm2, ymm4, ymm6, 0x31
    vperm2f128 ymm3, ymm5, ymm7, 0x31
    vmovups [rbp], ymm0
    vmovups [rbp + 32], ymm1
    vmovups [rbp + 64], ymm2
    vmovups [rbp + 96], ymm3

    add     r13, 32
    add     r14, 32
    add     r15, 32
    add     rbx, 32
    add     rbp, 128
    dec     r10
    jnz     .Lstage0_loop
    jmp     .Lstage0_exp_check

# ---- Stage 0 for n == 8 (q0 == 2, 2 butterflies) --------------------------
.Ln8_stage0:
    vmovups xmm0, [rdi]
    vmovups xmm1, [rdi + 16]
    vmovups xmm2, [rdi + 32]
    vmovups xmm3, [rdi + 48]

    vpand   xmm4, xmm0, xmm12
    vpand   xmm5, xmm1, xmm12
    vpand   xmm6, xmm2, xmm12
    vpand   xmm7, xmm3, xmm12
    vpmaxud xmm4, xmm4, xmm5
    vpmaxud xmm6, xmm6, xmm7
    vpmaxud xmm4, xmm4, xmm6
    vpmaxud ymm13, ymm13, ymm4

    vxorps  xmm0, xmm0, xmm11
    vxorps  xmm1, xmm1, xmm11
    vxorps  xmm2, xmm2, xmm11
    vxorps  xmm3, xmm3, xmm11

    vaddps  xmm4, xmm0, xmm2
    vsubps  xmm5, xmm0, xmm2
    vaddps  xmm6, xmm1, xmm3
    vsubps  xmm7, xmm1, xmm3

    vaddps  xmm0, xmm4, xmm6            # y0
    vsubps  xmm2, xmm4, xmm6            # y2
    vpermilps xmm7, xmm7, 0xB1
    vxorps  xmm7, xmm7, xmm15
    vaddps  xmm1, xmm5, xmm7            # y1
    vsubps  xmm3, xmm5, xmm7            # y3

    vunpcklpd xmm4, xmm0, xmm1          # [y0[0], y1[0]]
    vunpckhpd xmm5, xmm0, xmm1          # [y0[1], y1[1]]
    vunpcklpd xmm6, xmm2, xmm3          # [y2[0], y3[0]]
    vunpckhpd xmm7, xmm2, xmm3          # [y2[1], y3[1]]
    vmovups [r11], xmm4
    vmovups [r11 + 16], xmm6
    vmovups [r11 + 32], xmm5
    vmovups [r11 + 48], xmm7

.Lstage0_exp_check:
    vextracti128 xmm4, ymm13, 1
    vpmaxud xmm13, xmm13, xmm4
    vpshufd xmm4, xmm13, 0x4E
    vpmaxud xmm13, xmm13, xmm4
    vpshufd xmm4, xmm13, 0xB1
    vpmaxud xmm13, xmm13, xmm4
    vmovd   eax, xmm13
    cmp     eax, 0x70000000
    jae     .Ldecline

    mov     rax, [rsp + 16]
    mov     rdx, [rsp + 24]
    mov     [rsp + 16], rdx
    mov     [rsp + 24], rax
    mov     rbp, 4

.Lradix4_stage_check:
    mov     r8, [rsp + 8]
    lea     rax, [rbp * 4]
    cmp     rax, r8
    ja      .Lcheck_radix2
    je      .Lradix4_final_stage

    # ---- Intermediate radix-4 stage ---------------------------------------
    mov     r10, r8
    shl     r10, 1                      # quarter_bytes = (n / 4) * 8 = n * 2
    mov     r11, rbp
    shl     r11, 3                      # m_bytes = m * 8
    mov     [rsp + 48], r10
    mov     [rsp + 56], r11

    mov     rdi, [rsp + 16]
    lea     rax, [rdi + r10]
    mov     [rsp + 40], rax
    mov     r12, [rsp + 24]

.Lradix4_mid_k:
    mov     r10, [rsp + 48]
    mov     r11, [rsp + 56]
    lea     rsi, [rdi + r10]
    lea     rdx, [rsi + r10]
    lea     rcx, [rdx + r10]
    lea     r13, [r12 + r11]
    lea     r14, [r13 + r11]
    lea     r15, [r14 + r11]
    mov     rax, [rsp + 32]
    lea     r8, [rax + r11]
    lea     r9, [r8 + r11]
    mov     rbx, rbp
    shr     rbx, 2                      # m / 4 >= 1

.p2align 4
.Lradix4_mid_j:
    vmovups ymm0, [rdi]
    vmovups ymm1, [rsi]
    vmovups ymm2, [rdx]
    vmovups ymm3, [rcx]

    vmovups ymm4, [rax]
    vmovsldup ymm5, ymm4
    vmovshdup ymm4, ymm4
    vpermilps ymm6, ymm1, 0xB1
    vmulps  ymm6, ymm6, ymm4
    vfmaddsub231ps ymm6, ymm1, ymm5

    vmovups ymm4, [r8]
    vmovsldup ymm5, ymm4
    vmovshdup ymm4, ymm4
    vpermilps ymm7, ymm2, 0xB1
    vmulps  ymm7, ymm7, ymm4
    vfmaddsub231ps ymm7, ymm2, ymm5

    vmovups ymm4, [r9]
    vmovsldup ymm5, ymm4
    vmovshdup ymm4, ymm4
    vpermilps ymm8, ymm3, 0xB1
    vmulps  ymm8, ymm8, ymm4
    vfmaddsub231ps ymm8, ymm3, ymm5

    vaddps  ymm1, ymm0, ymm7
    vsubps  ymm2, ymm0, ymm7
    vaddps  ymm3, ymm6, ymm8
    vsubps  ymm4, ymm6, ymm8

    vaddps  ymm0, ymm1, ymm3
    vsubps  ymm1, ymm1, ymm3
    vpermilps ymm4, ymm4, 0xB1
    vxorps  ymm4, ymm4, ymm15
    vaddps  ymm5, ymm2, ymm4
    vsubps  ymm6, ymm2, ymm4

    vmovups [r12], ymm0
    vmovups [r13], ymm5
    vmovups [r14], ymm1
    vmovups [r15], ymm6

    add     rdi, 32
    add     rsi, 32
    add     rdx, 32
    add     rcx, 32
    add     r12, 32
    add     r13, 32
    add     r14, 32
    add     r15, 32
    add     rax, 32
    add     r8, 32
    add     r9, 32
    dec     rbx
    jnz     .Lradix4_mid_j

    mov     r12, r15
    cmp     rdi, [rsp + 40]
    jb      .Lradix4_mid_k

    mov     r11, [rsp + 56]
    lea     r10, [r11 + r11 * 2]
    add     [rsp + 32], r10
    shl     rbp, 2
    mov     rax, [rsp + 16]
    mov     rdx, [rsp + 24]
    mov     [rsp + 16], rdx
    mov     [rsp + 24], rax
    jmp     .Lradix4_stage_check

# ---- Final radix-4 stage --------------------------------------------------
.Lradix4_final_stage:
    mov     r11, rbp
    shl     r11, 3
    mov     rdi, [rsp + 16]
    lea     rsi, [rdi + r11]
    lea     rdx, [rsi + r11]
    lea     rcx, [rdx + r11]
    mov     r12, [rsp + 24]
    lea     r13, [r12 + r11]
    lea     r14, [r13 + r11]
    lea     r15, [r14 + r11]
    mov     rax, [rsp + 32]
    lea     r8, [rax + r11]
    lea     r9, [r8 + r11]
    mov     rbx, rbp
    shr     rbx, 2

.p2align 4
.Lradix4_final_j:
    vmovups ymm0, [rdi]
    vmovups ymm1, [rsi]
    vmovups ymm2, [rdx]
    vmovups ymm3, [rcx]

    vmovups ymm4, [rax]
    vmovsldup ymm5, ymm4
    vmovshdup ymm4, ymm4
    vpermilps ymm6, ymm1, 0xB1
    vmulps  ymm6, ymm6, ymm4
    vfmaddsub231ps ymm6, ymm1, ymm5

    vmovups ymm4, [r8]
    vmovsldup ymm5, ymm4
    vmovshdup ymm4, ymm4
    vpermilps ymm7, ymm2, 0xB1
    vmulps  ymm7, ymm7, ymm4
    vfmaddsub231ps ymm7, ymm2, ymm5

    vmovups ymm4, [r9]
    vmovsldup ymm5, ymm4
    vmovshdup ymm4, ymm4
    vpermilps ymm8, ymm3, 0xB1
    vmulps  ymm8, ymm8, ymm4
    vfmaddsub231ps ymm8, ymm3, ymm5

    vaddps  ymm1, ymm0, ymm7
    vsubps  ymm2, ymm0, ymm7
    vaddps  ymm3, ymm6, ymm8
    vsubps  ymm4, ymm6, ymm8

    vaddps  ymm0, ymm1, ymm3
    vsubps  ymm1, ymm1, ymm3
    vpermilps ymm4, ymm4, 0xB1
    vxorps  ymm4, ymm4, ymm15
    vaddps  ymm5, ymm2, ymm4
    vsubps  ymm6, ymm2, ymm4

    vmulps  ymm0, ymm0, ymm14
    vmulps  ymm5, ymm5, ymm14
    vmulps  ymm1, ymm1, ymm14
    vmulps  ymm6, ymm6, ymm14

    vmovups [r12], ymm0
    vmovups [r13], ymm5
    vmovups [r14], ymm1
    vmovups [r15], ymm6

    add     rdi, 32
    add     rsi, 32
    add     rdx, 32
    add     rcx, 32
    add     r12, 32
    add     r13, 32
    add     r14, 32
    add     r15, 32
    add     rax, 32
    add     r8, 32
    add     r9, 32
    dec     rbx
    jnz     .Lradix4_final_j
    jmp     .Ldone

# ---- Optional trailing radix-2 stage (m == n / 2 >= 4) --------------------
.Lcheck_radix2:
    cmp     rbp, [rsp + 8]
    jae     .Ldone

    mov     r11, rbp
    shl     r11, 3
    mov     rdi, [rsp + 16]
    lea     rsi, [rdi + r11]
    mov     r12, [rsp + 24]
    lea     r13, [r12 + r11]
    mov     rax, [rsp + 32]
    mov     rbx, rbp
    shr     rbx, 2

.p2align 4
.Lradix2_j:
    vmovups ymm0, [rdi]
    vmovups ymm1, [rsi]
    vmovups ymm4, [rax]
    vmovsldup ymm5, ymm4
    vmovshdup ymm4, ymm4
    vpermilps ymm6, ymm1, 0xB1
    vmulps  ymm6, ymm6, ymm4
    vfmaddsub231ps ymm6, ymm1, ymm5

    vaddps  ymm2, ymm0, ymm6
    vsubps  ymm3, ymm0, ymm6
    vmulps  ymm2, ymm2, ymm14
    vmulps  ymm3, ymm3, ymm14
    vmovups [r12], ymm2
    vmovups [r13], ymm3

    add     rdi, 32
    add     rsi, 32
    add     r12, 32
    add     r13, 32
    add     rax, 32
    dec     rbx
    jnz     .Lradix2_j

.Ldone:
    xor     eax, eax
    jmp     .Lepilogue

.Ldecline:
    mov     rax, -1

.Lepilogue:
    vzeroupper
    add     rsp, 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

.size fft_inexact_c64, .-fft_inexact_c64
.section .note.GNU-stack,"",@progbits
