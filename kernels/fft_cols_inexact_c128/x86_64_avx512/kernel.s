.intel_syntax noprefix
# fft_cols_inexact_c128 — x86-64 AVX-512 (x86-64-v4) cross-column leaf kernel
#
# Prototype:
#   size_t fft_cols_inexact_c128(
#       const double _Complex *x,      # rdi: read-only input, (rows, cols) C-contiguous
#       const double _Complex *tw,     # rsi: read-only stage-packed twiddles, rows complex128
#       double _Complex *out,          # rdx: output buffer, (rows, cols) C-contiguous
#       double _Complex *scratch,      # rcx: working buffer, rows * min(cols, 16) complex128
#       size_t rows,                   # r8:  power-of-two transform length in [1, 262_144]
#       size_t cols,                   # r9:  column count >= 1
#       int64_t direction,             # [rsp + 8]: < 0 forward FFT, > 0 inverse FFT
#       double scale                   # xmm0: real output scale factor
#   );
#
# Algorithm:
#   Zero-transpose cross-column auto-sorting Stockham radix-4 FFT with an
#   optional trailing radix-2 stage when log2(rows) is odd. Within each row
#   step, twiddles are broadcast once across 4 columns per 512-bit ZMM register
#   (`vbroadcastsd zmm`), with optional 2-col YMM and 1-col XMM tails.
#   - Uses zmm24..zmm31 for twiddles, conjugation mask, and scale factor.
#   - Stage 0 checks IEEE-754 exponent bits via integer AVX-512F/VL
#     (`vpandd` + `vpmaxud`) without touching FP flags; any component with
#     biased exponent >= 0x700 (|v| >= 2^769, inf, or any NaN) returns
#     HK_KERNEL_DECLINED (-1).
#   - When cols <= 16, all columns run in one strip ping-ponging between `out`
#     and `scratch`. When cols > 16, columns are tiled in 8-column strips
#     ping-ponging between two `(rows, 8)` halves of `scratch`, writing the
#     final stage directly into `out`.
#
# Runs vzeroupper before every ret. Uses only x86-64-v4 instructions.
# No external calls, no writable data.

# Fast single-quad (4-column) radix-4 butterfly using zmm24..zmm29 twiddles, zmm30 conj.
# Optionally multiplies output by zmm31 (scale*conj).
.macro COL_R4_QUAD off, r0, r1, r2, r3, t0, t1, t2, t3, scale=0
    vmovupd \r0, [rdi + \off]
    vmovupd \r1, [rsi + \off]
    vmovupd \r2, [rdx + \off]
    vmovupd \r3, [rcx + \off]

    vpermilpd \t0, \r1, 0x55
    vmulpd  \t0, \t0, zmm25
    vfmaddsub231pd \t0, \r1, zmm24      # b

    vpermilpd \t1, \r2, 0x55
    vmulpd  \t1, \t1, zmm27
    vfmaddsub231pd \t1, \r2, zmm26      # c

    vpermilpd \t2, \r3, 0x55
    vmulpd  \t2, \t2, zmm29
    vfmaddsub231pd \t2, \r3, zmm28      # d

    vaddpd  \r1, \r0, \t1               # t0
    vsubpd  \r2, \r0, \t1               # t1
    vaddpd  \r3, \t0, \t2               # t2
    vsubpd  \t3, \t0, \t2               # t3

    vaddpd  \r0, \r1, \r3               # y0
    vsubpd  \r1, \r1, \r3               # y2
    vpermilpd \t3, \t3, 0x55
    vxorpd  \t3, \t3, zmm30             # -i * t3
    vaddpd  \r3, \r2, \t3               # y1
    vsubpd  \r2, \r2, \t3               # y3
.if \scale
    vmulpd  \r0, \r0, zmm31
    vmulpd  \r3, \r3, zmm31
    vmulpd  \r1, \r1, zmm31
    vmulpd  \r2, \r2, zmm31
.endif
    vmovupd [rbp + \off], \r0
    vmovupd [r13 + \off], \r3
    vmovupd [r14 + \off], \r1
    vmovupd [r15 + \off], \r2
.endm

.section .rodata
.p2align 6
.Lconst_abs_hi:
    .long 0x00000000, 0x7FFFFFFF, 0x00000000, 0x7FFFFFFF
    .long 0x00000000, 0x7FFFFFFF, 0x00000000, 0x7FFFFFFF
    .long 0x00000000, 0x7FFFFFFF, 0x00000000, 0x7FFFFFFF
    .long 0x00000000, 0x7FFFFFFF, 0x00000000, 0x7FFFFFFF
.Lconst_conj:
    .quad 0x0000000000000000, 0x8000000000000000
    .quad 0x0000000000000000, 0x8000000000000000
    .quad 0x0000000000000000, 0x8000000000000000
    .quad 0x0000000000000000, 0x8000000000000000
.Lconst_ones:
    .double 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0

.text
.globl fft_cols_inexact_c128
.type fft_cols_inexact_c128, @function
.p2align 4

fft_cols_inexact_c128:
    cmp     r8, 2
    ja      .Lrows_ge4
    je      .Lrows2

# ---- rows == 1: scale all cols elements directly --------------------------
.Lrows1:
    vmovdqa32 zmm3, [rip + .Lconst_abs_hi]
    vpxord  zmm4, zmm4, zmm4
    vbroadcastsd zmm0, xmm0
    mov     rax, r9
    shr     rax, 2                      # quads = cols / 4
    test    rax, rax
    jz      .Lrows1_tail2
.p2align 4
.Lrows1_quad:
    vmovupd zmm1, [rdi]
    vpandd  zmm2, zmm1, zmm3
    vpmaxud zmm4, zmm4, zmm2
    vmulpd  zmm1, zmm1, zmm0
    vmovupd [rdx], zmm1
    add     rdi, 64
    add     rdx, 64
    dec     rax
    jnz     .Lrows1_quad
.Lrows1_tail2:
    test    r9, 2
    jz      .Lrows1_tail1
    vmovupd ymm1, [rdi]
    vpandd  ymm2, ymm1, ymm3
    vpmaxud zmm4, zmm4, zmm2
    vmulpd  ymm1, ymm1, ymm0
    vmovupd [rdx], ymm1
    add     rdi, 32
    add     rdx, 32
.Lrows1_tail1:
    test    r9, 1
    jz      .Lrows1_check
    vmovupd xmm1, [rdi]
    vpandd  xmm2, xmm1, xmm3
    vpmaxud zmm4, zmm4, zmm2
    vmulpd  xmm1, xmm1, xmm0
    vmovupd [rdx], xmm1
.Lrows1_check:
    vextracti64x4 ymm2, zmm4, 1
    vpmaxud ymm4, ymm4, ymm2
    vextracti128 xmm2, ymm4, 1
    vpmaxud xmm4, xmm4, xmm2
    vpshufd xmm2, xmm4, 0x4E
    vpmaxud xmm4, xmm4, xmm2
    vpshufd xmm2, xmm4, 0xB1
    vpmaxud xmm4, xmm4, xmm2
    vmovd   eax, xmm4
    cmp     eax, 0x70000000
    jae     .Ldecline_nosave_vzu
    xor     eax, eax
    vzeroupper
    ret

# ---- rows == 2: radix-2 across all cols elements --------------------------
.Lrows2:
    vmovdqa32 zmm3, [rip + .Lconst_abs_hi]
    vpxord  zmm4, zmm4, zmm4
    vbroadcastsd zmm0, xmm0
    mov     r10, r9
    shl     r10, 4                      # stride_bytes = cols * 16
    mov     r11, rdi                    # r0
    add     rdi, r10                    # r1
    lea     rcx, [rdx + r10]            # d1
    mov     rax, r9
    shr     rax, 2                      # quads = cols / 4
    test    rax, rax
    jz      .Lrows2_tail2
.p2align 4
.Lrows2_quad:
    vmovupd zmm1, [r11]
    vmovupd zmm2, [rdi]
    vpandd  zmm5, zmm1, zmm3
    vpandd  zmm6, zmm2, zmm3
    vpmaxud zmm5, zmm5, zmm6
    vpmaxud zmm4, zmm4, zmm5
    vaddpd  zmm5, zmm1, zmm2
    vsubpd  zmm6, zmm1, zmm2
    vmulpd  zmm5, zmm5, zmm0
    vmulpd  zmm6, zmm6, zmm0
    vmovupd [rdx], zmm5
    vmovupd [rcx], zmm6
    add     r11, 64
    add     rdi, 64
    add     rdx, 64
    add     rcx, 64
    dec     rax
    jnz     .Lrows2_quad
.Lrows2_tail2:
    test    r9, 2
    jz      .Lrows2_tail1
    vmovupd ymm1, [r11]
    vmovupd ymm2, [rdi]
    vpandd  ymm5, ymm1, ymm3
    vpandd  ymm6, ymm2, ymm3
    vpmaxud ymm5, ymm5, ymm6
    vpmaxud zmm4, zmm4, zmm5
    vaddpd  ymm5, ymm1, ymm2
    vsubpd  ymm6, ymm1, ymm2
    vmulpd  ymm5, ymm5, ymm0
    vmulpd  ymm6, ymm6, ymm0
    vmovupd [rdx], ymm5
    vmovupd [rcx], ymm6
    add     r11, 32
    add     rdi, 32
    add     rdx, 32
    add     rcx, 32
.Lrows2_tail1:
    test    r9, 1
    jz      .Lrows2_check
    vmovupd xmm1, [r11]
    vmovupd xmm2, [rdi]
    vpandd  xmm5, xmm1, xmm3
    vpandd  xmm6, xmm2, xmm3
    vpmaxud xmm5, xmm5, xmm6
    vpmaxud zmm4, zmm4, zmm5
    vaddpd  xmm5, xmm1, xmm2
    vsubpd  xmm6, xmm1, xmm2
    vmulpd  xmm5, xmm5, xmm0
    vmulpd  xmm6, xmm6, xmm0
    vmovupd [rdx], xmm5
    vmovupd [rcx], xmm6
.Lrows2_check:
    vextracti64x4 ymm2, zmm4, 1
    vpmaxud ymm4, ymm4, ymm2
    vextracti128 xmm2, ymm4, 1
    vpmaxud xmm4, xmm4, xmm2
    vpshufd xmm2, xmm4, 0x4E
    vpmaxud xmm4, xmm4, xmm2
    vpshufd xmm2, xmm4, 0xB1
    vpmaxud xmm4, xmm4, xmm2
    vmovd   eax, xmm4
    cmp     eax, 0x70000000
    jae     .Ldecline_nosave_vzu
    xor     eax, eax
    vzeroupper
    ret

.Ldecline_nosave_vzu:
    mov     rax, -1
    vzeroupper
    ret

# ---- rows >= 4 ------------------------------------------------------------
.Lrows_ge4:
    # Read 7th integer argument `direction` before pushing callee-saved regs.
    mov     r10, [rsp + 8]

    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 168

    # Stack locals (16-byte aligned rsp):
    #   [rsp + 0]   = x
    #   [rsp + 8]   = tw
    #   [rsp + 16]  = out
    #   [rsp + 24]  = scratch
    #   [rsp + 32]  = rows
    #   [rsp + 40]  = cols
    #   [rsp + 48]  = inv (0 or 1)
    #   [rsp + 56]  = c0
    #   [rsp + 64]  = b
    #   [rsp + 72]  = xs
    #   [rsp + 80]  = outs
    #   [rsp + 88]  = src
    #   [rsp + 96]  = dst
    #   [rsp + 104] = buf_stride (b * 16)
    #   [rsp + 112] = twp
    #   [rsp + 120] = m (or k_cnt during Stage 0)
    #   [rsp + 128] = pa_end / stage0_x_gap
    #   [rsp + 136] = quarter_bytes / stage0_dst_gap / final src_gap
    #   [rsp + 144] = m_bytes / final dst_gap
    #   [rsp + 152] = direct_pingpong / mid gap
    #   [rsp + 160] = stages

    mov     [rsp + 0], rdi
    mov     [rsp + 8], rsi
    mov     [rsp + 16], rdx
    mov     [rsp + 24], rcx
    mov     [rsp + 32], r8
    mov     [rsp + 40], r9

    xor     eax, eax
    test    r10, r10
    setg    al
    mov     [rsp + 48], rax

    # zmm30 = .Lconst_conj
    # zmm31 = [scale, inv ? -scale : scale, ...]
    vmovapd zmm30, [rip + .Lconst_conj]
    vbroadcastsd zmm31, xmm0
    test    rax, rax
    jz      .Lscale_ready
    vxorpd  zmm31, zmm31, zmm30
.Lscale_ready:

    tzcnt   rax, r8
    inc     rax
    shr     rax, 1
    mov     [rsp + 160], rax            # stages

    mov     QWORD PTR [rsp + 56], 0     # c0 = 0

.Lstrip_loop:
    mov     r9, [rsp + 40]              # cols
    mov     rcx, [rsp + 56]             # c0
    cmp     r9, 16
    ja      .Lstrip_tiled
    mov     [rsp + 64], r9              # b = cols
    mov     QWORD PTR [rsp + 152], 1    # direct_pingpong = 1
    jmp     .Lstrip_start
.Lstrip_tiled:
    mov     rax, r9
    sub     rax, rcx
    cmp     rax, 8
    mov     rbx, 8
    cmova   rax, rbx                    # b = min(8, cols - c0)
    mov     [rsp + 64], rax
    mov     QWORD PTR [rsp + 152], 0    # direct_pingpong = 0

.Lstrip_start:
    shl     rcx, 4
    mov     rax, [rsp + 0]
    add     rax, rcx
    mov     [rsp + 72], rax             # xs
    mov     rdx, [rsp + 16]
    add     rdx, rcx
    mov     [rsp + 80], rdx             # outs

    mov     rbx, [rsp + 64]
    shl     rbx, 4
    mov     [rsp + 104], rbx            # buf_stride = b * 16

    mov     rsi, [rsp + 24]             # scratch
    mov     r8, [rsp + 32]              # rows
    mov     rax, [rsp + 160]            # stages
    cmp     QWORD PTR [rsp + 152], 0
    je      .Linit_tiled_bufs
    test    rax, 1
    mov     r10, rsi
    mov     r11, rdx
    cmovnz  r10, rdx                    # dst = outs if odd
    cmovnz  r11, rsi                    # src = scratch if odd
    jmp     .Linit_bufs_done
.Linit_tiled_bufs:
    mov     r12, r8
    shl     r12, 7                      # 8 * rows * 16
    mov     r10, rsi                    # dst = scratch
    lea     r11, [rsi + r12]            # src = scratch + 8 * rows
.Linit_bufs_done:
    mov     [rsp + 96], r10             # dst
    mov     [rsp + 88], r11             # src

    # ---- Stage 0: radix-4, m = 1, q0 = rows / 4 --------------------------
    cmp     r8, 4
    je      .Lstage0_single
    mov     rbp, r10                    # stage0_dst = dst
    mov     r12, rbx                    # stage0_dst_stride = buf_stride
    cmp     QWORD PTR [rsp + 152], 0
    je      .Lstage0_strides_ready
    test    rax, 1
    jz      .Lstage0_strides_ready
    mov     r12, r9
    shl     r12, 4                      # cols * 16
    jmp     .Lstage0_strides_ready
.Lstage0_single:
    mov     rbp, rdx                    # outs
    mov     r12, r9
    shl     r12, 4

.Lstage0_strides_ready:
    vmovdqa32 zmm13, [rip + .Lconst_abs_hi]
    vpxord  zmm12, zmm12, zmm12         # max_hi
    vpxord  zmm11, zmm11, zmm11         # input_conj_mask
    cmp     QWORD PTR [rsp + 48], 0
    je      .Lstage0_conj_ready
    vmovapd zmm11, zmm30
.Lstage0_conj_ready:
    vmovapd zmm10, [rip + .Lconst_ones]
    cmp     r8, 4
    jne     .Lstage0_scale_ready
    vmovapd zmm10, zmm31
.Lstage0_scale_ready:

    mov     r10, r9
    shl     r10, 4                      # x_stride = cols * 16
    mov     rax, r8
    shr     rax, 2                      # q0 = rows / 4
    mov     r11, rax
    imul    r11, r10                    # q0_x_bytes

    mov     rdi, [rsp + 72]
    lea     rsi, [rdi + r11]
    lea     rdx, [rsi + r11]
    lea     rcx, [rdx + r11]

    lea     r13, [rbp + r12]
    lea     r14, [r13 + r12]
    lea     r15, [r14 + r12]

    # processed_bytes = (b & ~3) * 16
    mov     rbx, [rsp + 64]
    mov     r8, rbx
    and     r8, -4
    shl     r8, 4
    sub     r10, r8                     # x_gap
    mov     [rsp + 128], r10
    mov     r9, r12
    sub     r9, r8                      # dst_gap
    lea     r9, [r9 + r12 * 2]
    add     r9, r12                     # d_k_gap = 3 * dst_stride + dst_gap
    mov     [rsp + 136], r9
    shr     rbx, 2                      # quads = b >> 2
    mov     [rsp + 120], rax            # k_cnt = q0

.p2align 4
.Lstage0_k:
    mov     r8, rbx
    test    r8, r8
    jz      .Lstage0_tail2

.p2align 4
.Lstage0_quad:
    vmovupd zmm0, [rdi]
    vmovupd zmm1, [rsi]
    vmovupd zmm2, [rdx]
    vmovupd zmm3, [rcx]

    vpandd  zmm4, zmm0, zmm13
    vpandd  zmm5, zmm1, zmm13
    vpandd  zmm6, zmm2, zmm13
    vpandd  zmm7, zmm3, zmm13
    vpmaxud zmm4, zmm4, zmm5
    vpmaxud zmm6, zmm6, zmm7
    vpmaxud zmm4, zmm4, zmm6
    vpmaxud zmm12, zmm12, zmm4

    vxorpd  zmm0, zmm0, zmm11
    vxorpd  zmm1, zmm1, zmm11
    vxorpd  zmm2, zmm2, zmm11
    vxorpd  zmm3, zmm3, zmm11

    vaddpd  zmm4, zmm0, zmm2
    vsubpd  zmm5, zmm0, zmm2
    vaddpd  zmm6, zmm1, zmm3
    vsubpd  zmm7, zmm1, zmm3

    vaddpd  zmm0, zmm4, zmm6
    vsubpd  zmm2, zmm4, zmm6
    vpermilpd zmm7, zmm7, 0x55
    vxorpd  zmm7, zmm7, zmm30
    vaddpd  zmm1, zmm5, zmm7
    vsubpd  zmm3, zmm5, zmm7

    vmulpd  zmm0, zmm0, zmm10
    vmulpd  zmm1, zmm1, zmm10
    vmulpd  zmm2, zmm2, zmm10
    vmulpd  zmm3, zmm3, zmm10

    vmovupd [rbp], zmm0
    vmovupd [r13], zmm1
    vmovupd [r14], zmm2
    vmovupd [r15], zmm3

    add     rdi, 64
    add     rsi, 64
    add     rdx, 64
    add     rcx, 64
    add     rbp, 64
    add     r13, 64
    add     r14, 64
    add     r15, 64
    dec     r8
    jnz     .Lstage0_quad

.Lstage0_tail2:
    mov     r8, [rsp + 64]
    and     r8, 3
    jz      .Lstage0_next_k
    xor     r9d, r9d                    # byte offset for tail
    test    r8, 2
    jz      .Lstage0_tail1
    vmovupd ymm0, [rdi]
    vmovupd ymm1, [rsi]
    vmovupd ymm2, [rdx]
    vmovupd ymm3, [rcx]

    vpandd  ymm4, ymm0, ymm13
    vpandd  ymm5, ymm1, ymm13
    vpandd  ymm6, ymm2, ymm13
    vpandd  ymm7, ymm3, ymm13
    vpmaxud ymm4, ymm4, ymm5
    vpmaxud ymm6, ymm6, ymm7
    vpmaxud ymm4, ymm4, ymm6
    vpmaxud zmm12, zmm12, zmm4

    vxorpd  ymm0, ymm0, ymm11
    vxorpd  ymm1, ymm1, ymm11
    vxorpd  ymm2, ymm2, ymm11
    vxorpd  ymm3, ymm3, ymm11

    vaddpd  ymm4, ymm0, ymm2
    vsubpd  ymm5, ymm0, ymm2
    vaddpd  ymm6, ymm1, ymm3
    vsubpd  ymm7, ymm1, ymm3

    vaddpd  ymm0, ymm4, ymm6
    vsubpd  ymm2, ymm4, ymm6
    vpermilpd ymm7, ymm7, 0x5
    vxorpd  ymm7, ymm7, ymm30
    vaddpd  ymm1, ymm5, ymm7
    vsubpd  ymm3, ymm5, ymm7

    vmulpd  ymm0, ymm0, ymm10
    vmulpd  ymm1, ymm1, ymm10
    vmulpd  ymm2, ymm2, ymm10
    vmulpd  ymm3, ymm3, ymm10

    vmovupd [rbp], ymm0
    vmovupd [r13], ymm1
    vmovupd [r14], ymm2
    vmovupd [r15], ymm3
    mov     r9d, 32
.Lstage0_tail1:
    test    r8, 1
    jz      .Lstage0_next_k
    vmovupd xmm0, [rdi + r9]
    vmovupd xmm1, [rsi + r9]
    vmovupd xmm2, [rdx + r9]
    vmovupd xmm3, [rcx + r9]

    vpandd  xmm4, xmm0, xmm13
    vpandd  xmm5, xmm1, xmm13
    vpandd  xmm6, xmm2, xmm13
    vpandd  xmm7, xmm3, xmm13
    vpmaxud xmm4, xmm4, xmm5
    vpmaxud xmm6, xmm6, xmm7
    vpmaxud xmm4, xmm4, xmm6
    vpmaxud zmm12, zmm12, zmm4

    vxorpd  xmm0, xmm0, xmm11
    vxorpd  xmm1, xmm1, xmm11
    vxorpd  xmm2, xmm2, xmm11
    vxorpd  xmm3, xmm3, xmm11

    vaddpd  xmm4, xmm0, xmm2
    vsubpd  xmm5, xmm0, xmm2
    vaddpd  xmm6, xmm1, xmm3
    vsubpd  xmm7, xmm1, xmm3

    vaddpd  xmm0, xmm4, xmm6
    vsubpd  xmm2, xmm4, xmm6
    vpermilpd xmm7, xmm7, 0x1
    vxorpd  xmm7, xmm7, xmm30
    vaddpd  xmm1, xmm5, xmm7
    vsubpd  xmm3, xmm5, xmm7

    vmulpd  xmm0, xmm0, xmm10
    vmulpd  xmm1, xmm1, xmm10
    vmulpd  xmm2, xmm2, xmm10
    vmulpd  xmm3, xmm3, xmm10

    vmovupd [rbp + r9], xmm0
    vmovupd [r13 + r9], xmm1
    vmovupd [r14 + r9], xmm2
    vmovupd [r15 + r9], xmm3

.Lstage0_next_k:
    mov     r8, [rsp + 128]
    mov     r9, [rsp + 136]
    add     rdi, r8
    add     rsi, r8
    add     rdx, r8
    add     rcx, r8
    add     rbp, r9
    add     r13, r9
    add     r14, r9
    add     r15, r9
    dec     QWORD PTR [rsp + 120]
    jnz     .Lstage0_k

    # Check Stage-0 max exponent bits across strip.
    vextracti64x4 ymm4, zmm12, 1
    vpmaxud ymm12, ymm12, ymm4
    vextracti128 xmm4, ymm12, 1
    vpmaxud xmm12, xmm12, xmm4
    vpshufd xmm4, xmm12, 0x4E
    vpmaxud xmm12, xmm12, xmm4
    vpshufd xmm4, xmm12, 0xB1
    vpmaxud xmm12, xmm12, xmm4
    vmovd   eax, xmm12
    cmp     eax, 0x70000000
    jae     .Ldecline

    cmp     QWORD PTR [rsp + 32], 4
    je      .Lstrip_next

    mov     rax, [rsp + 88]
    mov     rdx, [rsp + 96]
    mov     [rsp + 88], rdx
    mov     [rsp + 96], rax
    mov     rax, [rsp + 8]
    mov     [rsp + 112], rax
    mov     QWORD PTR [rsp + 120], 4

.Lradix4_stage_check:
    mov     rax, [rsp + 120]
    shl     rax, 2
    cmp     rax, [rsp + 32]
    ja      .Lcheck_radix2
    je      .Lradix4_final_stage

    # ---- Intermediate radix-4 stage (4 * m < rows, unscaled) -------------
    mov     r8, [rsp + 32]
    shr     r8, 2
    mov     r10, [rsp + 104]            # buf_stride
    imul    r8, r10                     # quarter_bytes
    mov     r9, [rsp + 120]
    imul    r9, r10                     # m_bytes
    mov     [rsp + 136], r8
    mov     [rsp + 144], r9

    mov     rdi, [rsp + 88]
    lea     rax, [rdi + r8]
    mov     [rsp + 128], rax            # pa_end
    mov     rbp, [rsp + 96]

    mov     rbx, [rsp + 64]
    mov     rax, rbx
    and     rax, -4
    shl     rax, 4
    sub     r10, rax
    mov     [rsp + 152], r10            # gap = buf_stride - (b & ~3)*16
    shr     rbx, 2                      # quads

.Lradix4_mid_k:
    mov     r8, [rsp + 136]
    mov     r9, [rsp + 144]
    lea     rsi, [rdi + r8]
    lea     rdx, [rsi + r8]
    lea     rcx, [rdx + r8]

    lea     r13, [rbp + r9]
    lea     r14, [r13 + r9]
    lea     r15, [r14 + r9]

    mov     rax, [rsp + 112]            # w1
    mov     r10, [rsp + 120]            # m
    mov     r11, r10
    shl     r11, 4
    lea     r8, [rax + r11]             # w2
    lea     r9, [r8 + r11]              # w3

    cmp     QWORD PTR [rsp + 64], 8
    je      .Lradix4_mid_b8
    cmp     QWORD PTR [rsp + 64], 16
    je      .Lradix4_mid_b16
    cmp     QWORD PTR [rsp + 64], 4
    je      .Lradix4_mid_b4

.p2align 4
.Lradix4_mid_j:
    vbroadcastsd zmm24, [rax]
    vbroadcastsd zmm25, [rax + 8]
    vbroadcastsd zmm26, [r8]
    vbroadcastsd zmm27, [r8 + 8]
    vbroadcastsd zmm28, [r9]
    vbroadcastsd zmm29, [r9 + 8]
    add     rax, 16
    add     r8, 16
    add     r9, 16

    mov     r11, rbx
    test    r11, r11
    jz      .Lradix4_mid_tail2

.p2align 4
.Lradix4_mid_c:
    vmovupd zmm0, [rdi]
    vmovupd zmm1, [rsi]
    vmovupd zmm2, [rdx]
    vmovupd zmm3, [rcx]

    vpermilpd zmm4, zmm1, 0x55
    vmulpd  zmm4, zmm4, zmm25
    vfmaddsub231pd zmm4, zmm1, zmm24

    vpermilpd zmm5, zmm2, 0x55
    vmulpd  zmm5, zmm5, zmm27
    vfmaddsub231pd zmm5, zmm2, zmm26

    vpermilpd zmm6, zmm3, 0x55
    vmulpd  zmm6, zmm6, zmm29
    vfmaddsub231pd zmm6, zmm3, zmm28

    vaddpd  zmm1, zmm0, zmm5
    vsubpd  zmm2, zmm0, zmm5
    vaddpd  zmm3, zmm4, zmm6
    vsubpd  zmm7, zmm4, zmm6

    vaddpd  zmm0, zmm1, zmm3
    vsubpd  zmm1, zmm1, zmm3
    vpermilpd zmm7, zmm7, 0x55
    vxorpd  zmm7, zmm7, zmm30
    vaddpd  zmm3, zmm2, zmm7
    vsubpd  zmm2, zmm2, zmm7

    vmovupd [rbp], zmm0
    vmovupd [r13], zmm3
    vmovupd [r14], zmm1
    vmovupd [r15], zmm2

    add     rdi, 64
    add     rsi, 64
    add     rdx, 64
    add     rcx, 64
    add     rbp, 64
    add     r13, 64
    add     r14, 64
    add     r15, 64
    dec     r11
    jnz     .Lradix4_mid_c

.Lradix4_mid_tail2:
    mov     r11, [rsp + 64]
    and     r11, 3
    jz      .Lradix4_mid_next_j
    xor     r12d, r12d
    test    r11, 2
    jz      .Lradix4_mid_tail1
    vmovupd ymm0, [rdi]
    vmovupd ymm1, [rsi]
    vmovupd ymm2, [rdx]
    vmovupd ymm3, [rcx]

    vpermilpd ymm4, ymm1, 0x5
    vmulpd  ymm4, ymm4, ymm25
    vfmaddsub231pd ymm4, ymm1, ymm24

    vpermilpd ymm5, ymm2, 0x5
    vmulpd  ymm5, ymm5, ymm27
    vfmaddsub231pd ymm5, ymm2, ymm26

    vpermilpd ymm6, ymm3, 0x5
    vmulpd  ymm6, ymm6, ymm29
    vfmaddsub231pd ymm6, ymm3, ymm28

    vaddpd  ymm1, ymm0, ymm5
    vsubpd  ymm2, ymm0, ymm5
    vaddpd  ymm3, ymm4, ymm6
    vsubpd  ymm7, ymm4, ymm6

    vaddpd  ymm0, ymm1, ymm3
    vsubpd  ymm1, ymm1, ymm3
    vpermilpd ymm7, ymm7, 0x5
    vxorpd  ymm7, ymm7, ymm30
    vaddpd  ymm3, ymm2, ymm7
    vsubpd  ymm2, ymm2, ymm7

    vmovupd [rbp], ymm0
    vmovupd [r13], ymm3
    vmovupd [r14], ymm1
    vmovupd [r15], ymm2
    mov     r12d, 32
.Lradix4_mid_tail1:
    test    r11, 1
    jz      .Lradix4_mid_next_j
    vmovupd xmm0, [rdi + r12]
    vmovupd xmm1, [rsi + r12]
    vmovupd xmm2, [rdx + r12]
    vmovupd xmm3, [rcx + r12]

    vpermilpd xmm4, xmm1, 0x1
    vmulpd  xmm4, xmm4, xmm25
    vfmaddsub231pd xmm4, xmm1, xmm24

    vpermilpd xmm5, xmm2, 0x1
    vmulpd  xmm5, xmm5, xmm27
    vfmaddsub231pd xmm5, xmm2, xmm26

    vpermilpd xmm6, xmm3, 0x1
    vmulpd  xmm6, xmm6, xmm29
    vfmaddsub231pd xmm6, xmm3, xmm28

    vaddpd  xmm1, xmm0, xmm5
    vsubpd  xmm2, xmm0, xmm5
    vaddpd  xmm3, xmm4, xmm6
    vsubpd  xmm7, xmm4, xmm6

    vaddpd  xmm0, xmm1, xmm3
    vsubpd  xmm1, xmm1, xmm3
    vpermilpd xmm7, xmm7, 0x1
    vxorpd  xmm7, xmm7, xmm30
    vaddpd  xmm3, xmm2, xmm7
    vsubpd  xmm2, xmm2, xmm7

    vmovupd [rbp + r12], xmm0
    vmovupd [r13 + r12], xmm3
    vmovupd [r14 + r12], xmm1
    vmovupd [r15 + r12], xmm2

.Lradix4_mid_next_j:
    mov     r11, [rsp + 152]
    add     rdi, r11
    add     rsi, r11
    add     rdx, r11
    add     rcx, r11
    add     rbp, r11
    add     r13, r11
    add     r14, r11
    add     r15, r11
    dec     r10
    jnz     .Lradix4_mid_j

    mov     r9, [rsp + 144]
    lea     r9, [r9 + r9 * 2]
    add     rbp, r9
    cmp     rdi, [rsp + 128]
    jb      .Lradix4_mid_k
    jmp     .Lradix4_mid_done

.p2align 4
.Lradix4_mid_b4:
    vbroadcastsd zmm24, [rax]
    vbroadcastsd zmm25, [rax + 8]
    vbroadcastsd zmm26, [r8]
    vbroadcastsd zmm27, [r8 + 8]
    vbroadcastsd zmm28, [r9]
    vbroadcastsd zmm29, [r9 + 8]
    COL_R4_QUAD 0, zmm0, zmm1, zmm2, zmm3, zmm4, zmm5, zmm6, zmm7, 0
    add     rax, 16
    add     r8, 16
    add     r9, 16
    add     rdi, 64
    add     rsi, 64
    add     rdx, 64
    add     rcx, 64
    add     rbp, 64
    add     r13, 64
    add     r14, 64
    add     r15, 64
    dec     r10
    jnz     .Lradix4_mid_b4
    mov     r9, [rsp + 144]
    lea     r9, [r9 + r9 * 2]
    add     rbp, r9
    cmp     rdi, [rsp + 128]
    jb      .Lradix4_mid_k
    jmp     .Lradix4_mid_done

.p2align 4
.Lradix4_mid_b8:
    vbroadcastsd zmm24, [rax]
    vbroadcastsd zmm25, [rax + 8]
    vbroadcastsd zmm26, [r8]
    vbroadcastsd zmm27, [r8 + 8]
    vbroadcastsd zmm28, [r9]
    vbroadcastsd zmm29, [r9 + 8]
    COL_R4_QUAD 0,  zmm0, zmm1, zmm2, zmm3, zmm4, zmm5, zmm6, zmm7, 0
    COL_R4_QUAD 64, zmm8, zmm9, zmm10, zmm11, zmm12, zmm13, zmm14, zmm15, 0
    add     rax, 16
    add     r8, 16
    add     r9, 16
    add     rdi, 128
    add     rsi, 128
    add     rdx, 128
    add     rcx, 128
    add     rbp, 128
    add     r13, 128
    add     r14, 128
    add     r15, 128
    dec     r10
    jnz     .Lradix4_mid_b8
    mov     r9, [rsp + 144]
    lea     r9, [r9 + r9 * 2]
    add     rbp, r9
    cmp     rdi, [rsp + 128]
    jb      .Lradix4_mid_k
    jmp     .Lradix4_mid_done

.p2align 4
.Lradix4_mid_b16:
    vbroadcastsd zmm24, [rax]
    vbroadcastsd zmm25, [rax + 8]
    vbroadcastsd zmm26, [r8]
    vbroadcastsd zmm27, [r8 + 8]
    vbroadcastsd zmm28, [r9]
    vbroadcastsd zmm29, [r9 + 8]
    COL_R4_QUAD 0,   zmm0, zmm1, zmm2, zmm3, zmm4, zmm5, zmm6, zmm7, 0
    COL_R4_QUAD 64,  zmm8, zmm9, zmm10, zmm11, zmm12, zmm13, zmm14, zmm15, 0
    COL_R4_QUAD 128, zmm0, zmm1, zmm2, zmm3, zmm4, zmm5, zmm6, zmm7, 0
    COL_R4_QUAD 192, zmm8, zmm9, zmm10, zmm11, zmm12, zmm13, zmm14, zmm15, 0
    add     rax, 16
    add     r8, 16
    add     r9, 16
    add     rdi, 256
    add     rsi, 256
    add     rdx, 256
    add     rcx, 256
    add     rbp, 256
    add     r13, 256
    add     r14, 256
    add     r15, 256
    dec     r10
    jnz     .Lradix4_mid_b16
    mov     r9, [rsp + 144]
    lea     r9, [r9 + r9 * 2]
    add     rbp, r9
    cmp     rdi, [rsp + 128]
    jb      .Lradix4_mid_k

.Lradix4_mid_done:

    mov     r10, [rsp + 120]
    mov     r11, r10
    shl     r11, 4
    lea     r11, [r11 + r11 * 2]
    add     [rsp + 112], r11
    shl     r10, 2
    mov     [rsp + 120], r10
    mov     rax, [rsp + 88]
    mov     rdx, [rsp + 96]
    mov     [rsp + 88], rdx
    mov     [rsp + 96], rax
    jmp     .Lradix4_stage_check

# ---- Final radix-4 stage (4 * m == rows, q == 1, write to `outs`) -------
.Lradix4_final_stage:
    mov     r10, [rsp + 120]
    mov     r11, [rsp + 104]            # buf_stride
    mov     r12, [rsp + 40]
    shl     r12, 4                      # o_stride = cols * 16
    mov     r8, r10
    imul    r8, r11                     # m_src_bytes
    mov     r9, r10
    imul    r9, r12                     # m_dst_bytes

    mov     rdi, [rsp + 88]
    lea     rsi, [rdi + r8]
    lea     rdx, [rsi + r8]
    lea     rcx, [rdx + r8]

    mov     rbp, [rsp + 80]             # outs
    lea     r13, [rbp + r9]
    lea     r14, [r13 + r9]
    lea     r15, [r14 + r9]

    mov     rbx, [rsp + 64]
    mov     rax, rbx
    and     rax, -4
    shl     rax, 4
    sub     r11, rax                    # src_gap
    sub     r12, rax                    # dst_gap
    mov     [rsp + 136], r11
    mov     [rsp + 144], r12
    shr     rbx, 2                      # quads

    mov     rax, [rsp + 112]            # w1
    mov     r11, r10
    shl     r11, 4
    lea     r8, [rax + r11]             # w2
    lea     r9, [r8 + r11]              # w3

    cmp     QWORD PTR [rsp + 64], 8
    je      .Lradix4_final_b8_setup
    cmp     QWORD PTR [rsp + 64], 16
    je      .Lradix4_final_b16_setup
    cmp     QWORD PTR [rsp + 64], 4
    je      .Lradix4_final_b4_setup

.p2align 4
.Lradix4_final_j:
    vbroadcastsd zmm24, [rax]
    vbroadcastsd zmm25, [rax + 8]
    vbroadcastsd zmm26, [r8]
    vbroadcastsd zmm27, [r8 + 8]
    vbroadcastsd zmm28, [r9]
    vbroadcastsd zmm29, [r9 + 8]
    add     rax, 16
    add     r8, 16
    add     r9, 16

    mov     r11, rbx
    test    r11, r11
    jz      .Lradix4_final_tail2

.p2align 4
.Lradix4_final_c:
    vmovupd zmm0, [rdi]
    vmovupd zmm1, [rsi]
    vmovupd zmm2, [rdx]
    vmovupd zmm3, [rcx]

    vpermilpd zmm4, zmm1, 0x55
    vmulpd  zmm4, zmm4, zmm25
    vfmaddsub231pd zmm4, zmm1, zmm24

    vpermilpd zmm5, zmm2, 0x55
    vmulpd  zmm5, zmm5, zmm27
    vfmaddsub231pd zmm5, zmm2, zmm26

    vpermilpd zmm6, zmm3, 0x55
    vmulpd  zmm6, zmm6, zmm29
    vfmaddsub231pd zmm6, zmm3, zmm28

    vaddpd  zmm1, zmm0, zmm5
    vsubpd  zmm2, zmm0, zmm5
    vaddpd  zmm3, zmm4, zmm6
    vsubpd  zmm7, zmm4, zmm6

    vaddpd  zmm0, zmm1, zmm3
    vsubpd  zmm1, zmm1, zmm3
    vpermilpd zmm7, zmm7, 0x55
    vxorpd  zmm7, zmm7, zmm30
    vaddpd  zmm3, zmm2, zmm7
    vsubpd  zmm2, zmm2, zmm7

    vmulpd  zmm0, zmm0, zmm31
    vmulpd  zmm3, zmm3, zmm31
    vmulpd  zmm1, zmm1, zmm31
    vmulpd  zmm2, zmm2, zmm31

    vmovupd [rbp], zmm0
    vmovupd [r13], zmm3
    vmovupd [r14], zmm1
    vmovupd [r15], zmm2

    add     rdi, 64
    add     rsi, 64
    add     rdx, 64
    add     rcx, 64
    add     rbp, 64
    add     r13, 64
    add     r14, 64
    add     r15, 64
    dec     r11
    jnz     .Lradix4_final_c

.Lradix4_final_tail2:
    mov     r11, [rsp + 64]
    and     r11, 3
    jz      .Lradix4_final_next_j
    xor     r12d, r12d
    test    r11, 2
    jz      .Lradix4_final_tail1
    vmovupd ymm0, [rdi]
    vmovupd ymm1, [rsi]
    vmovupd ymm2, [rdx]
    vmovupd ymm3, [rcx]

    vpermilpd ymm4, ymm1, 0x5
    vmulpd  ymm4, ymm4, ymm25
    vfmaddsub231pd ymm4, ymm1, ymm24

    vpermilpd ymm5, ymm2, 0x5
    vmulpd  ymm5, ymm5, ymm27
    vfmaddsub231pd ymm5, ymm2, ymm26

    vpermilpd ymm6, ymm3, 0x5
    vmulpd  ymm6, ymm6, ymm29
    vfmaddsub231pd ymm6, ymm3, ymm28

    vaddpd  ymm1, ymm0, ymm5
    vsubpd  ymm2, ymm0, ymm5
    vaddpd  ymm3, ymm4, ymm6
    vsubpd  ymm7, ymm4, ymm6

    vaddpd  ymm0, ymm1, ymm3
    vsubpd  ymm1, ymm1, ymm3
    vpermilpd ymm7, ymm7, 0x5
    vxorpd  ymm7, ymm7, ymm30
    vaddpd  ymm3, ymm2, ymm7
    vsubpd  ymm2, ymm2, ymm7

    vmulpd  ymm0, ymm0, ymm31
    vmulpd  ymm3, ymm3, ymm31
    vmulpd  ymm1, ymm1, ymm31
    vmulpd  ymm2, ymm2, ymm31

    vmovupd [rbp], ymm0
    vmovupd [r13], ymm3
    vmovupd [r14], ymm1
    vmovupd [r15], ymm2
    mov     r12d, 32
.Lradix4_final_tail1:
    test    r11, 1
    jz      .Lradix4_final_next_j
    vmovupd xmm0, [rdi + r12]
    vmovupd xmm1, [rsi + r12]
    vmovupd xmm2, [rdx + r12]
    vmovupd xmm3, [rcx + r12]

    vpermilpd xmm4, xmm1, 0x1
    vmulpd  xmm4, xmm4, xmm25
    vfmaddsub231pd xmm4, xmm1, xmm24

    vpermilpd xmm5, xmm2, 0x1
    vmulpd  xmm5, xmm5, xmm27
    vfmaddsub231pd xmm5, xmm2, xmm26

    vpermilpd xmm6, xmm3, 0x1
    vmulpd  xmm6, xmm6, xmm29
    vfmaddsub231pd xmm6, xmm3, xmm28

    vaddpd  xmm1, xmm0, xmm5
    vsubpd  xmm2, xmm0, xmm5
    vaddpd  xmm3, xmm4, xmm6
    vsubpd  xmm7, xmm4, xmm6

    vaddpd  xmm0, xmm1, xmm3
    vsubpd  xmm1, xmm1, xmm3
    vpermilpd xmm7, xmm7, 0x1
    vxorpd  xmm7, xmm7, xmm30
    vaddpd  xmm3, xmm2, xmm7
    vsubpd  xmm2, xmm2, xmm7

    vmulpd  xmm0, xmm0, xmm31
    vmulpd  xmm3, xmm3, xmm31
    vmulpd  xmm1, xmm1, xmm31
    vmulpd  xmm2, xmm2, xmm31

    vmovupd [rbp + r12], xmm0
    vmovupd [r13 + r12], xmm3
    vmovupd [r14 + r12], xmm1
    vmovupd [r15 + r12], xmm2

.Lradix4_final_next_j:
    mov     r11, [rsp + 136]
    mov     r12, [rsp + 144]
    add     rdi, r11
    add     rsi, r11
    add     rdx, r11
    add     rcx, r11
    add     rbp, r12
    add     r13, r12
    add     r14, r12
    add     r15, r12
    dec     r10
    jnz     .Lradix4_final_j

    jmp     .Lstrip_next

.Lradix4_final_b4_setup:
    mov     r12, [rsp + 40]
    shl     r12, 4                      # o_stride
.p2align 4
.Lradix4_final_b4:
    vbroadcastsd zmm24, [rax]
    vbroadcastsd zmm25, [rax + 8]
    vbroadcastsd zmm26, [r8]
    vbroadcastsd zmm27, [r8 + 8]
    vbroadcastsd zmm28, [r9]
    vbroadcastsd zmm29, [r9 + 8]
    COL_R4_QUAD 0, zmm0, zmm1, zmm2, zmm3, zmm4, zmm5, zmm6, zmm7, 1
    add     rax, 16
    add     r8, 16
    add     r9, 16
    add     rdi, 64
    add     rsi, 64
    add     rdx, 64
    add     rcx, 64
    add     rbp, r12
    add     r13, r12
    add     r14, r12
    add     r15, r12
    dec     r10
    jnz     .Lradix4_final_b4
    jmp     .Lstrip_next

.Lradix4_final_b8_setup:
    mov     r12, [rsp + 40]
    shl     r12, 4                      # o_stride
.p2align 4
.Lradix4_final_b8:
    vbroadcastsd zmm24, [rax]
    vbroadcastsd zmm25, [rax + 8]
    vbroadcastsd zmm26, [r8]
    vbroadcastsd zmm27, [r8 + 8]
    vbroadcastsd zmm28, [r9]
    vbroadcastsd zmm29, [r9 + 8]
    COL_R4_QUAD 0,  zmm0, zmm1, zmm2, zmm3, zmm4, zmm5, zmm6, zmm7, 1
    COL_R4_QUAD 64, zmm8, zmm9, zmm10, zmm11, zmm12, zmm13, zmm14, zmm15, 1
    add     rax, 16
    add     r8, 16
    add     r9, 16
    add     rdi, 128
    add     rsi, 128
    add     rdx, 128
    add     rcx, 128
    add     rbp, r12
    add     r13, r12
    add     r14, r12
    add     r15, r12
    dec     r10
    jnz     .Lradix4_final_b8
    jmp     .Lstrip_next

.Lradix4_final_b16_setup:
    mov     r12, [rsp + 40]
    shl     r12, 4                      # o_stride
.p2align 4
.Lradix4_final_b16:
    vbroadcastsd zmm24, [rax]
    vbroadcastsd zmm25, [rax + 8]
    vbroadcastsd zmm26, [r8]
    vbroadcastsd zmm27, [r8 + 8]
    vbroadcastsd zmm28, [r9]
    vbroadcastsd zmm29, [r9 + 8]
    COL_R4_QUAD 0,   zmm0, zmm1, zmm2, zmm3, zmm4, zmm5, zmm6, zmm7, 1
    COL_R4_QUAD 64,  zmm8, zmm9, zmm10, zmm11, zmm12, zmm13, zmm14, zmm15, 1
    COL_R4_QUAD 128, zmm0, zmm1, zmm2, zmm3, zmm4, zmm5, zmm6, zmm7, 1
    COL_R4_QUAD 192, zmm8, zmm9, zmm10, zmm11, zmm12, zmm13, zmm14, zmm15, 1
    add     rax, 16
    add     r8, 16
    add     r9, 16
    add     rdi, 256
    add     rsi, 256
    add     rdx, 256
    add     rcx, 256
    add     rbp, r12
    add     r13, r12
    add     r14, r12
    add     r15, r12
    dec     r10
    jnz     .Lradix4_final_b16
    jmp     .Lstrip_next

# ---- Optional trailing radix-2 stage (m == rows / 2, write to `outs`) ---
.Lcheck_radix2:
    mov     r10, [rsp + 120]
    cmp     r10, [rsp + 32]
    jae     .Lstrip_next

    mov     r11, [rsp + 104]            # buf_stride
    mov     r12, [rsp + 40]
    shl     r12, 4                      # o_stride
    mov     r8, r10
    imul    r8, r11
    mov     r9, r10
    imul    r9, r12

    mov     rdi, [rsp + 88]
    lea     rsi, [rdi + r8]
    mov     rbp, [rsp + 80]
    lea     r13, [rbp + r9]

    mov     rbx, [rsp + 64]
    mov     rax, rbx
    and     rax, -4
    shl     rax, 4
    sub     r11, rax                    # src_gap
    sub     r12, rax                    # dst_gap
    shr     rbx, 2                      # quads
    mov     rax, [rsp + 112]            # w1

.p2align 4
.Lradix2_j:
    vbroadcastsd zmm24, [rax]
    vbroadcastsd zmm25, [rax + 8]
    add     rax, 16

    mov     rcx, rbx
    test    rcx, rcx
    jz      .Lradix2_tail2

.p2align 4
.Lradix2_c:
    vmovupd zmm0, [rdi]
    vmovupd zmm1, [rsi]
    vpermilpd zmm4, zmm1, 0x55
    vmulpd  zmm4, zmm4, zmm25
    vfmaddsub231pd zmm4, zmm1, zmm24
    vaddpd  zmm2, zmm0, zmm4
    vsubpd  zmm3, zmm0, zmm4
    vmulpd  zmm2, zmm2, zmm31
    vmulpd  zmm3, zmm3, zmm31
    vmovupd [rbp], zmm2
    vmovupd [r13], zmm3
    add     rdi, 64
    add     rsi, 64
    add     rbp, 64
    add     r13, 64
    dec     rcx
    jnz     .Lradix2_c

.Lradix2_tail2:
    mov     rcx, [rsp + 64]
    and     rcx, 3
    jz      .Lradix2_next_j
    xor     r14d, r14d
    test    rcx, 2
    jz      .Lradix2_tail1
    vmovupd ymm0, [rdi]
    vmovupd ymm1, [rsi]
    vpermilpd ymm4, ymm1, 0x5
    vmulpd  ymm4, ymm4, ymm25
    vfmaddsub231pd ymm4, ymm1, ymm24
    vaddpd  ymm2, ymm0, ymm4
    vsubpd  ymm3, ymm0, ymm4
    vmulpd  ymm2, ymm2, ymm31
    vmulpd  ymm3, ymm3, ymm31
    vmovupd [rbp], ymm2
    vmovupd [r13], ymm3
    mov     r14d, 32
.Lradix2_tail1:
    test    rcx, 1
    jz      .Lradix2_next_j
    vmovupd xmm0, [rdi + r14]
    vmovupd xmm1, [rsi + r14]
    vpermilpd xmm4, xmm1, 0x1
    vmulpd  xmm4, xmm4, xmm25
    vfmaddsub231pd xmm4, xmm1, xmm24
    vaddpd  xmm2, xmm0, xmm4
    vsubpd  xmm3, xmm0, xmm4
    vmulpd  xmm2, xmm2, xmm31
    vmulpd  xmm3, xmm3, xmm31
    vmovupd [rbp + r14], xmm2
    vmovupd [r13 + r14], xmm3

.Lradix2_next_j:
    add     rdi, r11
    add     rsi, r11
    add     rbp, r12
    add     r13, r12
    dec     r10
    jnz     .Lradix2_j

.Lstrip_next:
    mov     rax, [rsp + 56]
    add     rax, [rsp + 64]
    mov     [rsp + 56], rax
    cmp     rax, [rsp + 40]
    jb      .Lstrip_loop

.Ldone:
    xor     eax, eax
    jmp     .Lepilogue

.Ldecline:
    mov     rax, -1

.Lepilogue:
    vzeroupper
    add     rsp, 168
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

.size fft_cols_inexact_c128, .-fft_cols_inexact_c128
.section .note.GNU-stack,"",@progbits
