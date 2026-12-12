.intel_syntax noprefix
# fft_cols_inexact_c128 — x86-64 AVX2+FMA (x86-64-v3) cross-column leaf kernel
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
#   step, twiddles are broadcast once across all columns (`vbroadcastsd`), and
#   columns run in parallel (`ymm` 2-col pairs + `xmm` 1-col tail).
#   When cols <= 16, all columns run in one strip ping-ponging between `out`
#   and `scratch`. When cols > 16, columns are tiled in 8-column strips
#   ping-ponging between two `(rows, 8)` halves of `scratch`, writing the
#   final stage directly into `out`.
#   Stage 0 checks IEEE-754 exponent bits via integer AVX2 (`vpand` + `vpmaxud`)
#   without touching FP flags; any component with biased exponent >= 0x700
#   (|v| >= 2^769, inf, or any NaN) returns HK_KERNEL_DECLINED (-1).
#
# Runs vzeroupper before every ret. Uses only x86-64-v3 instructions.
# No external calls, no writable data.

.section .rodata
.p2align 5
.Lconst_abs_hi:
    .long 0x00000000, 0x7FFFFFFF, 0x00000000, 0x7FFFFFFF
    .long 0x00000000, 0x7FFFFFFF, 0x00000000, 0x7FFFFFFF
.Lconst_conj:
    .quad 0x0000000000000000, 0x8000000000000000
    .quad 0x0000000000000000, 0x8000000000000000
.Lconst_ones:
    .double 1.0, 1.0, 1.0, 1.0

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
    vmovdqa ymm3, [rip + .Lconst_abs_hi]
    vpxor   ymm4, ymm4, ymm4
    vbroadcastsd ymm0, xmm0
    mov     rax, r9
    shr     rax, 1                      # pairs = cols / 2
    test    rax, rax
    jz      .Lrows1_tail
.p2align 4
.Lrows1_pair:
    vmovupd ymm1, [rdi]
    vpand   ymm2, ymm1, ymm3
    vpmaxud ymm4, ymm4, ymm2
    vmulpd  ymm1, ymm1, ymm0
    vmovupd [rdx], ymm1
    add     rdi, 32
    add     rdx, 32
    dec     rax
    jnz     .Lrows1_pair
.Lrows1_tail:
    test    r9, 1
    jz      .Lrows1_check
    vmovupd xmm1, [rdi]
    vpand   xmm2, xmm1, xmm3
    vpmaxud ymm4, ymm4, ymm2
    vmulpd  xmm1, xmm1, xmm0
    vmovupd [rdx], xmm1
.Lrows1_check:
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
    vmovdqa ymm3, [rip + .Lconst_abs_hi]
    vpxor   ymm4, ymm4, ymm4
    vbroadcastsd ymm0, xmm0
    mov     r10, r9
    shl     r10, 4                      # stride_bytes = cols * 16
    mov     r11, rdi                    # r0
    add     rdi, r10                    # r1
    lea     rcx, [rdx + r10]            # d1
    mov     rax, r9
    shr     rax, 1                      # pairs = cols / 2
    test    rax, rax
    jz      .Lrows2_tail
.p2align 4
.Lrows2_pair:
    vmovupd ymm1, [r11]
    vmovupd ymm2, [rdi]
    vpand   ymm5, ymm1, ymm3
    vpand   ymm6, ymm2, ymm3
    vpmaxud ymm5, ymm5, ymm6
    vpmaxud ymm4, ymm4, ymm5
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
    dec     rax
    jnz     .Lrows2_pair
.Lrows2_tail:
    test    r9, 1
    jz      .Lrows2_check
    vmovupd xmm1, [r11]
    vmovupd xmm2, [rdi]
    vpand   xmm5, xmm1, xmm3
    vpand   xmm6, xmm2, xmm3
    vpmaxud xmm5, xmm5, xmm6
    vpmaxud ymm4, ymm4, ymm5
    vaddpd  xmm5, xmm1, xmm2
    vsubpd  xmm6, xmm1, xmm2
    vmulpd  xmm5, xmm5, xmm0
    vmulpd  xmm6, xmm6, xmm0
    vmovupd [rdx], xmm5
    vmovupd [rcx], xmm6
.Lrows2_check:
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
    #   [rsp + 120] = m (or stages during Stage 0 setup)
    #   [rsp + 128] = pa_end / stage0_x_gap
    #   [rsp + 136] = quarter_bytes / stage0_dst_gap
    #   [rsp + 144] = m_bytes
    #   [rsp + 152] = direct_pingpong (0 or 1)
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
    mov     [rsp + 48], rax             # inv

    # ymm15 = .Lconst_conj
    # ymm14 = [scale, inv ? -scale : scale, ...]
    vmovapd ymm15, [rip + .Lconst_conj]
    vbroadcastsd ymm14, xmm0
    test    rax, rax
    jz      .Lscale_ready
    vxorpd  ymm14, ymm14, ymm15
.Lscale_ready:

    # stages = (tzcnt(rows) + 1) >> 1
    tzcnt   rax, r8
    inc     rax
    shr     rax, 1
    mov     [rsp + 160], rax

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
    sub     rax, rcx                    # remaining = cols - c0
    cmp     rax, 8
    mov     rbx, 8
    cmova   rax, rbx                    # b = min(8, cols - c0)
    mov     [rsp + 64], rax
    mov     QWORD PTR [rsp + 152], 0    # direct_pingpong = 0

.Lstrip_start:
    shl     rcx, 4                      # c0 * 16
    mov     rax, [rsp + 0]
    add     rax, rcx
    mov     [rsp + 72], rax             # xs = x + c0 * 16
    mov     rdx, [rsp + 16]
    add     rdx, rcx
    mov     [rsp + 80], rdx             # outs = out + c0 * 16

    mov     rbx, [rsp + 64]             # b
    shl     rbx, 4
    mov     [rsp + 104], rbx            # buf_stride = b * 16

    mov     rsi, [rsp + 24]             # scratch
    mov     r8, [rsp + 32]              # rows
    mov     rax, [rsp + 160]            # stages
    cmp     QWORD PTR [rsp + 152], 0
    je      .Linit_tiled_bufs
    test    rax, 1
    mov     r10, rsi                    # dst if even
    mov     r11, rdx                    # src if even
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
    # Stage-0 destination and stride:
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
    shl     r12, 4                      # cols * 16

.Lstage0_strides_ready:
    vmovdqa ymm13, [rip + .Lconst_abs_hi]
    vpxor   ymm12, ymm12, ymm12         # max_hi
    vpxor   ymm11, ymm11, ymm11         # input_conj_mask
    cmp     QWORD PTR [rsp + 48], 0
    je      .Lstage0_conj_ready
    vmovapd ymm11, ymm15
.Lstage0_conj_ready:
    vmovapd ymm10, [rip + .Lconst_ones]
    cmp     r8, 4
    jne     .Lstage0_scale_ready
    vmovapd ymm10, ymm14
.Lstage0_scale_ready:

    mov     r10, r9
    shl     r10, 4                      # x_stride = cols * 16
    mov     rax, r8
    shr     rax, 2                      # q0 = rows / 4
    mov     r11, rax
    imul    r11, r10                    # q0_x_bytes = q0 * x_stride

    mov     rdi, [rsp + 72]             # pa = xs
    lea     rsi, [rdi + r11]            # pb
    lea     rdx, [rsi + r11]            # pc
    lea     rcx, [rdx + r11]            # pd

    # d0 in rbp, d1..d3 in r13..r15
    lea     r13, [rbp + r12]            # d1
    lea     r14, [r13 + r12]            # d2
    lea     r15, [r14 + r12]            # d3

    # pair_bytes = (b >> 1) * 32 = (b & ~1) * 16
    mov     rbx, [rsp + 64]             # b
    mov     r8, rbx
    and     r8, -2
    shl     r8, 4                       # pair_bytes
    sub     r10, r8                     # x_gap = x_stride - pair_bytes
    mov     [rsp + 128], r10
    mov     r9, r12
    sub     r9, r8                      # dst_gap
    lea     r9, [r9 + r12 * 2]
    add     r9, r12                     # d_k_gap = 3 * dst_stride + dst_gap
    mov     [rsp + 136], r9
    shr     rbx, 1                      # pairs = b >> 1
    mov     [rsp + 120], rax            # k_cnt = q0

.p2align 4
.Lstage0_k:
    mov     r8, rbx                     # c_cnt = pairs
    test    r8, r8
    jz      .Lstage0_tail

.p2align 4
.Lstage0_pair:
    vmovupd ymm0, [rdi]
    vmovupd ymm1, [rsi]
    vmovupd ymm2, [rdx]
    vmovupd ymm3, [rcx]

    vpand   ymm4, ymm0, ymm13
    vpand   ymm5, ymm1, ymm13
    vpand   ymm6, ymm2, ymm13
    vpand   ymm7, ymm3, ymm13
    vpmaxud ymm4, ymm4, ymm5
    vpmaxud ymm6, ymm6, ymm7
    vpmaxud ymm4, ymm4, ymm6
    vpmaxud ymm12, ymm12, ymm4

    vxorpd  ymm0, ymm0, ymm11
    vxorpd  ymm1, ymm1, ymm11
    vxorpd  ymm2, ymm2, ymm11
    vxorpd  ymm3, ymm3, ymm11

    vaddpd  ymm4, ymm0, ymm2            # t0
    vsubpd  ymm5, ymm0, ymm2            # t1
    vaddpd  ymm6, ymm1, ymm3            # t2
    vsubpd  ymm7, ymm1, ymm3            # t3

    vaddpd  ymm0, ymm4, ymm6            # y0
    vsubpd  ymm2, ymm4, ymm6            # y2
    vpermilpd ymm7, ymm7, 0x5
    vxorpd  ymm7, ymm7, ymm15           # -i * t3
    vaddpd  ymm1, ymm5, ymm7            # y1
    vsubpd  ymm3, ymm5, ymm7            # y3

    vmulpd  ymm0, ymm0, ymm10
    vmulpd  ymm1, ymm1, ymm10
    vmulpd  ymm2, ymm2, ymm10
    vmulpd  ymm3, ymm3, ymm10

    vmovupd [rbp], ymm0
    vmovupd [r13], ymm1
    vmovupd [r14], ymm2
    vmovupd [r15], ymm3

    add     rdi, 32
    add     rsi, 32
    add     rdx, 32
    add     rcx, 32
    add     rbp, 32
    add     r13, 32
    add     r14, 32
    add     r15, 32
    dec     r8
    jnz     .Lstage0_pair

.Lstage0_tail:
    test    QWORD PTR [rsp + 64], 1
    jz      .Lstage0_next_k
    vmovupd xmm0, [rdi]
    vmovupd xmm1, [rsi]
    vmovupd xmm2, [rdx]
    vmovupd xmm3, [rcx]

    vpand   xmm4, xmm0, xmm13
    vpand   xmm5, xmm1, xmm13
    vpand   xmm6, xmm2, xmm13
    vpand   xmm7, xmm3, xmm13
    vpmaxud xmm4, xmm4, xmm5
    vpmaxud xmm6, xmm6, xmm7
    vpmaxud xmm4, xmm4, xmm6
    vpmaxud ymm12, ymm12, ymm4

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
    vxorpd  xmm7, xmm7, xmm15
    vaddpd  xmm1, xmm5, xmm7
    vsubpd  xmm3, xmm5, xmm7

    vmulpd  xmm0, xmm0, xmm10
    vmulpd  xmm1, xmm1, xmm10
    vmulpd  xmm2, xmm2, xmm10
    vmulpd  xmm3, xmm3, xmm10

    vmovupd [rbp], xmm0
    vmovupd [r13], xmm1
    vmovupd [r14], xmm2
    vmovupd [r15], xmm3

.Lstage0_next_k:
    mov     r8, [rsp + 128]             # x_gap
    mov     r9, [rsp + 136]             # d_k_gap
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

    # Swap src and dst: now src holds Stage 0 output.
    mov     rax, [rsp + 88]
    mov     rdx, [rsp + 96]
    mov     [rsp + 88], rdx
    mov     [rsp + 96], rax
    mov     rax, [rsp + 8]
    mov     [rsp + 112], rax            # twp = tw
    mov     QWORD PTR [rsp + 120], 4    # m = 4

.Lradix4_stage_check:
    mov     rax, [rsp + 120]            # m
    shl     rax, 2                      # 4 * m
    cmp     rax, [rsp + 32]             # vs rows
    ja      .Lcheck_radix2
    je      .Lradix4_final_stage

    # ---- Intermediate radix-4 stage (4 * m < rows, unscaled) -------------
    mov     r8, [rsp + 32]              # rows
    shr     r8, 2                       # rows / 4
    mov     r10, [rsp + 104]            # buf_stride = b * 16
    imul    r8, r10                     # quarter_bytes
    mov     r9, [rsp + 120]             # m
    imul    r9, r10                     # m_bytes
    mov     [rsp + 136], r8             # quarter_bytes
    mov     [rsp + 144], r9             # m_bytes

    mov     rdi, [rsp + 88]             # pa = src
    lea     rax, [rdi + r8]
    mov     [rsp + 128], rax            # pa_end
    mov     rbp, [rsp + 96]             # d0 = dst

    # gap = buf_stride - (b >> 1) * 32
    mov     rbx, [rsp + 64]
    mov     rax, rbx
    and     rax, -2
    shl     rax, 4
    sub     r10, rax
    mov     [rsp + 152], r10            # gap (wait: safe! strip_start re-sets direct_pingpong? Wait!)
    # CAREFUL: [rsp + 152] holds direct_pingpong, which is ONLY used in Lstrip_start!
    # So reusing [rsp + 152] for gap is safe once inside stage loops, OR use r11/stack!
    # Actually let's NOT overwrite [rsp + 152] just for clarity—wait, direct_pingpong IS
    # recomputed at every Lstrip_loop iteration in Lstrip_loop/Lstrip_tiled. So [rsp+152] is dead here.
    shr     rbx, 1                      # pairs

.Lradix4_mid_k:
    mov     r8, [rsp + 136]             # quarter_bytes
    mov     r9, [rsp + 144]             # m_bytes
    lea     rsi, [rdi + r8]             # pb
    lea     rdx, [rsi + r8]             # pc
    lea     rcx, [rdx + r8]             # pd

    lea     r13, [rbp + r9]             # d1
    lea     r14, [r13 + r9]             # d2
    lea     r15, [r14 + r9]             # d3

    mov     rax, [rsp + 112]            # w1 = twp
    mov     r10, [rsp + 120]            # m
    mov     r11, r10
    shl     r11, 4                      # m * 16
    lea     r8, [rax + r11]             # w2
    lea     r9, [r8 + r11]              # w3

.p2align 4
.Lradix4_mid_j:
    vbroadcastsd ymm8, [rax]
    vbroadcastsd ymm9, [rax + 8]
    vbroadcastsd ymm10, [r8]
    vbroadcastsd ymm11, [r8 + 8]
    vbroadcastsd ymm12, [r9]
    vbroadcastsd ymm13, [r9 + 8]
    add     rax, 16
    add     r8, 16
    add     r9, 16

    mov     r11, rbx                    # c_cnt = pairs
    test    r11, r11
    jz      .Lradix4_mid_tail

.p2align 4
.Lradix4_mid_c:
    vmovupd ymm0, [rdi]
    vmovupd ymm1, [rsi]
    vmovupd ymm2, [rdx]
    vmovupd ymm3, [rcx]

    vpermilpd ymm4, ymm1, 0x5
    vmulpd  ymm4, ymm4, ymm9
    vfmaddsub231pd ymm4, ymm1, ymm8     # b = b0 * w1

    vpermilpd ymm5, ymm2, 0x5
    vmulpd  ymm5, ymm5, ymm11
    vfmaddsub231pd ymm5, ymm2, ymm10    # c = c0 * w2

    vpermilpd ymm6, ymm3, 0x5
    vmulpd  ymm6, ymm6, ymm13
    vfmaddsub231pd ymm6, ymm3, ymm12    # d = d0 * w3

    vaddpd  ymm1, ymm0, ymm5            # t0
    vsubpd  ymm2, ymm0, ymm5            # t1
    vaddpd  ymm3, ymm4, ymm6            # t2
    vsubpd  ymm7, ymm4, ymm6            # t3

    vaddpd  ymm0, ymm1, ymm3            # y0
    vsubpd  ymm1, ymm1, ymm3            # y2
    vpermilpd ymm7, ymm7, 0x5
    vxorpd  ymm7, ymm7, ymm15           # -i * t3
    vaddpd  ymm3, ymm2, ymm7            # y1
    vsubpd  ymm2, ymm2, ymm7            # y3

    vmovupd [rbp], ymm0
    vmovupd [r13], ymm3
    vmovupd [r14], ymm1
    vmovupd [r15], ymm2

    add     rdi, 32
    add     rsi, 32
    add     rdx, 32
    add     rcx, 32
    add     rbp, 32
    add     r13, 32
    add     r14, 32
    add     r15, 32
    dec     r11
    jnz     .Lradix4_mid_c

.Lradix4_mid_tail:
    test    QWORD PTR [rsp + 64], 1
    jz      .Lradix4_mid_next_j
    vmovupd xmm0, [rdi]
    vmovupd xmm1, [rsi]
    vmovupd xmm2, [rdx]
    vmovupd xmm3, [rcx]

    vpermilpd xmm4, xmm1, 0x1
    vmulpd  xmm4, xmm4, xmm9
    vfmaddsub231pd xmm4, xmm1, xmm8

    vpermilpd xmm5, xmm2, 0x1
    vmulpd  xmm5, xmm5, xmm11
    vfmaddsub231pd xmm5, xmm2, xmm10

    vpermilpd xmm6, xmm3, 0x1
    vmulpd  xmm6, xmm6, xmm13
    vfmaddsub231pd xmm6, xmm3, xmm12

    vaddpd  xmm1, xmm0, xmm5
    vsubpd  xmm2, xmm0, xmm5
    vaddpd  xmm3, xmm4, xmm6
    vsubpd  xmm7, xmm4, xmm6

    vaddpd  xmm0, xmm1, xmm3
    vsubpd  xmm1, xmm1, xmm3
    vpermilpd xmm7, xmm7, 0x1
    vxorpd  xmm7, xmm7, xmm15
    vaddpd  xmm3, xmm2, xmm7
    vsubpd  xmm2, xmm2, xmm7

    vmovupd [rbp], xmm0
    vmovupd [r13], xmm3
    vmovupd [r14], xmm1
    vmovupd [r15], xmm2

.Lradix4_mid_next_j:
    mov     r11, [rsp + 152]            # gap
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

    mov     r9, [rsp + 144]             # m_bytes
    lea     r9, [r9 + r9 * 2]           # 3 * m_bytes
    add     rbp, r9
    cmp     rdi, [rsp + 128]            # pa_end
    jb      .Lradix4_mid_k

    # Advance twp by 3 * m * 16, m *= 4, swap src/dst.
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
    mov     r10, [rsp + 120]            # m = rows / 4
    mov     r11, [rsp + 104]            # buf_stride = b * 16
    mov     r12, [rsp + 40]
    shl     r12, 4                      # o_stride = cols * 16
    mov     r8, r10
    imul    r8, r11                     # m_src_bytes
    mov     r9, r10
    imul    r9, r12                     # m_dst_bytes

    mov     rdi, [rsp + 88]             # pa = src
    lea     rsi, [rdi + r8]
    lea     rdx, [rsi + r8]
    lea     rcx, [rdx + r8]

    mov     rbp, [rsp + 80]             # d0 = outs
    lea     r13, [rbp + r9]             # d1
    lea     r14, [r13 + r9]             # d2
    lea     r15, [r14 + r9]             # d3

    mov     rbx, [rsp + 64]             # b
    mov     rax, rbx
    and     rax, -2
    shl     rax, 4                      # pair_bytes
    sub     r11, rax                    # src_gap
    sub     r12, rax                    # dst_gap
    mov     [rsp + 136], r11
    mov     [rsp + 144], r12
    shr     rbx, 1                      # pairs

    mov     rax, [rsp + 112]            # w1 = twp
    mov     r11, r10
    shl     r11, 4                      # m * 16
    lea     r8, [rax + r11]             # w2
    lea     r9, [r8 + r11]              # w3

.p2align 4
.Lradix4_final_j:
    vbroadcastsd ymm8, [rax]
    vbroadcastsd ymm9, [rax + 8]
    vbroadcastsd ymm10, [r8]
    vbroadcastsd ymm11, [r8 + 8]
    vbroadcastsd ymm12, [r9]
    vbroadcastsd ymm13, [r9 + 8]
    add     rax, 16
    add     r8, 16
    add     r9, 16

    mov     r11, rbx
    test    r11, r11
    jz      .Lradix4_final_tail

.p2align 4
.Lradix4_final_c:
    vmovupd ymm0, [rdi]
    vmovupd ymm1, [rsi]
    vmovupd ymm2, [rdx]
    vmovupd ymm3, [rcx]

    vpermilpd ymm4, ymm1, 0x5
    vmulpd  ymm4, ymm4, ymm9
    vfmaddsub231pd ymm4, ymm1, ymm8

    vpermilpd ymm5, ymm2, 0x5
    vmulpd  ymm5, ymm5, ymm11
    vfmaddsub231pd ymm5, ymm2, ymm10

    vpermilpd ymm6, ymm3, 0x5
    vmulpd  ymm6, ymm6, ymm13
    vfmaddsub231pd ymm6, ymm3, ymm12

    vaddpd  ymm1, ymm0, ymm5
    vsubpd  ymm2, ymm0, ymm5
    vaddpd  ymm3, ymm4, ymm6
    vsubpd  ymm7, ymm4, ymm6

    vaddpd  ymm0, ymm1, ymm3
    vsubpd  ymm1, ymm1, ymm3
    vpermilpd ymm7, ymm7, 0x5
    vxorpd  ymm7, ymm7, ymm15
    vaddpd  ymm3, ymm2, ymm7
    vsubpd  ymm2, ymm2, ymm7

    vmulpd  ymm0, ymm0, ymm14
    vmulpd  ymm3, ymm3, ymm14
    vmulpd  ymm1, ymm1, ymm14
    vmulpd  ymm2, ymm2, ymm14

    vmovupd [rbp], ymm0
    vmovupd [r13], ymm3
    vmovupd [r14], ymm1
    vmovupd [r15], ymm2

    add     rdi, 32
    add     rsi, 32
    add     rdx, 32
    add     rcx, 32
    add     rbp, 32
    add     r13, 32
    add     r14, 32
    add     r15, 32
    dec     r11
    jnz     .Lradix4_final_c

.Lradix4_final_tail:
    test    QWORD PTR [rsp + 64], 1
    jz      .Lradix4_final_next_j
    vmovupd xmm0, [rdi]
    vmovupd xmm1, [rsi]
    vmovupd xmm2, [rdx]
    vmovupd xmm3, [rcx]

    vpermilpd xmm4, xmm1, 0x1
    vmulpd  xmm4, xmm4, xmm9
    vfmaddsub231pd xmm4, xmm1, xmm8

    vpermilpd xmm5, xmm2, 0x1
    vmulpd  xmm5, xmm5, xmm11
    vfmaddsub231pd xmm5, xmm2, xmm10

    vpermilpd xmm6, xmm3, 0x1
    vmulpd  xmm6, xmm6, xmm13
    vfmaddsub231pd xmm6, xmm3, xmm12

    vaddpd  xmm1, xmm0, xmm5
    vsubpd  xmm2, xmm0, xmm5
    vaddpd  xmm3, xmm4, xmm6
    vsubpd  xmm7, xmm4, xmm6

    vaddpd  xmm0, xmm1, xmm3
    vsubpd  xmm1, xmm1, xmm3
    vpermilpd xmm7, xmm7, 0x1
    vxorpd  xmm7, xmm7, xmm15
    vaddpd  xmm3, xmm2, xmm7
    vsubpd  xmm2, xmm2, xmm7

    vmulpd  xmm0, xmm0, xmm14
    vmulpd  xmm3, xmm3, xmm14
    vmulpd  xmm1, xmm1, xmm14
    vmulpd  xmm2, xmm2, xmm14

    vmovupd [rbp], xmm0
    vmovupd [r13], xmm3
    vmovupd [r14], xmm1
    vmovupd [r15], xmm2

.Lradix4_final_next_j:
    mov     r11, [rsp + 136]            # src_gap
    mov     r12, [rsp + 144]            # dst_gap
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

# ---- Optional trailing radix-2 stage (m == rows / 2, write to `outs`) ---
.Lcheck_radix2:
    mov     r10, [rsp + 120]            # m
    cmp     r10, [rsp + 32]
    jae     .Lstrip_next

    mov     r11, [rsp + 104]            # buf_stride
    mov     r12, [rsp + 40]
    shl     r12, 4                      # o_stride
    mov     r8, r10
    imul    r8, r11                     # m_src_bytes
    mov     r9, r10
    imul    r9, r12                     # m_dst_bytes

    mov     rdi, [rsp + 88]             # pa = src
    lea     rsi, [rdi + r8]             # pb
    mov     rbp, [rsp + 80]             # d0 = outs
    lea     r13, [rbp + r9]             # d1

    mov     rbx, [rsp + 64]             # b
    mov     rax, rbx
    and     rax, -2
    shl     rax, 4
    sub     r11, rax                    # src_gap
    sub     r12, rax                    # dst_gap
    shr     rbx, 1                      # pairs
    mov     rax, [rsp + 112]            # w1 = twp

.p2align 4
.Lradix2_j:
    vbroadcastsd ymm8, [rax]
    vbroadcastsd ymm9, [rax + 8]
    add     rax, 16

    mov     rcx, rbx
    test    rcx, rcx
    jz      .Lradix2_tail

.p2align 4
.Lradix2_c:
    vmovupd ymm0, [rdi]
    vmovupd ymm1, [rsi]
    vpermilpd ymm4, ymm1, 0x5
    vmulpd  ymm4, ymm4, ymm9
    vfmaddsub231pd ymm4, ymm1, ymm8     # b = b0 * w1
    vaddpd  ymm2, ymm0, ymm4
    vsubpd  ymm3, ymm0, ymm4
    vmulpd  ymm2, ymm2, ymm14
    vmulpd  ymm3, ymm3, ymm14
    vmovupd [rbp], ymm2
    vmovupd [r13], ymm3
    add     rdi, 32
    add     rsi, 32
    add     rbp, 32
    add     r13, 32
    dec     rcx
    jnz     .Lradix2_c

.Lradix2_tail:
    test    QWORD PTR [rsp + 64], 1
    jz      .Lradix2_next_j
    vmovupd xmm0, [rdi]
    vmovupd xmm1, [rsi]
    vpermilpd xmm4, xmm1, 0x1
    vmulpd  xmm4, xmm4, xmm9
    vfmaddsub231pd xmm4, xmm1, xmm8
    vaddpd  xmm2, xmm0, xmm4
    vsubpd  xmm3, xmm0, xmm4
    vmulpd  xmm2, xmm2, xmm14
    vmulpd  xmm3, xmm3, xmm14
    vmovupd [rbp], xmm2
    vmovupd [r13], xmm3

.Lradix2_next_j:
    add     rdi, r11
    add     rsi, r11
    add     rbp, r12
    add     r13, r12
    dec     r10
    jnz     .Lradix2_j

.Lstrip_next:
    mov     rax, [rsp + 56]             # c0
    add     rax, [rsp + 64]             # c0 += b
    mov     [rsp + 56], rax
    cmp     rax, [rsp + 40]             # c0 < cols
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
