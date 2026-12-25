.intel_syntax noprefix
# size_t compress_f64(const double *x, const bool *mask, double *out, size_t n);
#
# rdi = x, rsi = mask, rdx = out, rcx = n. Copies x[i] to out wherever mask[i]
# is not zero, in order, and returns how many were copied. `out` is a scratch
# buffer of n elements: stores may land anywhere inside it, and only the
# returned count of elements has to be right.
#
# AVX-512 (x86-64-v4) version. Sixty-four mask bytes are compared against zero
# in one `vpcmpneqb` into a 64-bit opmask register.
#   - zero mask: skipped completely
#   - 1..SPARSE_MAX set bits: fixed SPARSE_MAX scalar 8-byte copies via
#     `tzcnt`/`blsr`, avoiding vector loads/stores on sparse masks
#   - dense: eight 8-element `vpcompressq` instructions in register form,
#     storing 64 bytes per group and advancing `out` by each group's `popcnt`
#
# Paths, by what is left:
#   64 or more  blocks of 64: one 64-bit mask, skip, sparse scalar, or eight vpcompressq
#   8..63       one vpcompressq per 8 elements
#   1..7        one element at a time

# A block of 64 with more selected elements than this uses vpcompressq.
# At 5% density, P(count <= 6) = 95.6%.
.set SPARSE_MAX, 6

.text
.globl compress_f64
.type compress_f64, @function
.p2align 4
compress_f64:
    xor     r9d, r9d                    # elements written
    vpxor   xmm0, xmm0, xmm0
    mov     r11, rcx
    shr     r11, 6                      # blocks of 64
    jz      .Lgroups
.p2align 6
.Lblock:
    vpcmpneqb k1, zmm0, zmmword ptr [rsi]
    kmovq   rax, k1
    test    rax, rax
    jz      .Lnext_block
    popcnt  r10, rax
    cmp     r10, SPARSE_MAX
    ja      .Ldense
    # Sparse block: fixed SPARSE_MAX scalar copies. Bit 63 guarantees tzcnt
    # always returns an index in 0..63 inside the current block.
    bts     rax, 63
    tzcnt   r8, rax
    blsr    rax, rax
    mov     r8, [rdi + r8 * 8]
    mov     [rdx + r9 * 8], r8
    bts     rax, 63
    tzcnt   r8, rax
    blsr    rax, rax
    mov     r8, [rdi + r8 * 8]
    mov     [rdx + r9 * 8 + 8], r8
    bts     rax, 63
    tzcnt   r8, rax
    blsr    rax, rax
    mov     r8, [rdi + r8 * 8]
    mov     [rdx + r9 * 8 + 16], r8
    bts     rax, 63
    tzcnt   r8, rax
    blsr    rax, rax
    mov     r8, [rdi + r8 * 8]
    mov     [rdx + r9 * 8 + 24], r8
    bts     rax, 63
    tzcnt   r8, rax
    blsr    rax, rax
    mov     r8, [rdi + r8 * 8]
    mov     [rdx + r9 * 8 + 32], r8
    bts     rax, 63
    tzcnt   r8, rax
    blsr    rax, rax
    mov     r8, [rdi + r8 * 8]
    mov     [rdx + r9 * 8 + 40], r8
    add     r9, r10
.Lnext_block:
    add     rsi, 64
    add     rdi, 512
    dec     r11
    jnz     .Lblock
    jmp     .Lgroups

.p2align 4
.Ldense:
    kshiftrq k2, k1, 8
    kshiftrq k3, k1, 16
    kshiftrq k4, k1, 24
    kshiftrq k5, k1, 32
    kshiftrq k6, k1, 40
    kshiftrq k7, k1, 48

    vmovupd     zmm1, [rdi]
    vmovupd     zmm3, [rdi + 64]
    vmovupd     zmm5, [rdi + 128]
    vmovupd     zmm7, [rdi + 192]
    vpcompressq zmm2{k1}{z}, zmm1
    vpcompressq zmm4{k2}{z}, zmm3
    vpcompressq zmm6{k3}{z}, zmm5
    vpcompressq zmm8{k4}{z}, zmm7

    vmovupd [rdx + r9 * 8], zmm2
    movzx   r8d, al
    popcnt  r8d, r8d
    add     r9, r8

    shr     rax, 8
    vmovupd [rdx + r9 * 8], zmm4
    movzx   r8d, al
    popcnt  r8d, r8d
    add     r9, r8

    shr     rax, 8
    vmovupd [rdx + r9 * 8], zmm6
    movzx   r8d, al
    popcnt  r8d, r8d
    add     r9, r8

    shr     rax, 8
    vmovupd [rdx + r9 * 8], zmm8
    movzx   r8d, al
    popcnt  r8d, r8d
    add     r9, r8

    kshiftrq    k1, k1, 56
    vmovupd     zmm1, [rdi + 256]
    vmovupd     zmm3, [rdi + 320]
    vmovupd     zmm5, [rdi + 384]
    vmovupd     zmm7, [rdi + 448]
    vpcompressq zmm2{k5}{z}, zmm1
    vpcompressq zmm4{k6}{z}, zmm3
    vpcompressq zmm6{k7}{z}, zmm5
    vpcompressq zmm8{k1}{z}, zmm7

    shr     rax, 8
    vmovupd [rdx + r9 * 8], zmm2
    movzx   r8d, al
    popcnt  r8d, r8d
    add     r9, r8

    shr     rax, 8
    vmovupd [rdx + r9 * 8], zmm4
    movzx   r8d, al
    popcnt  r8d, r8d
    add     r9, r8

    shr     rax, 8
    vmovupd [rdx + r9 * 8], zmm6
    movzx   r8d, al
    popcnt  r8d, r8d
    add     r9, r8

    shr     rax, 8
    vmovupd [rdx + r9 * 8], zmm8
    popcnt  eax, eax
    add     r9, rax

    add     rsi, 64
    add     rdi, 512
    dec     r11
    jnz     .Lblock

.Lgroups:
    and     ecx, 63
    cmp     ecx, 8
    jb      .Ltail
.Lgroup:
    vmovq       xmm1, qword ptr [rsi]
    vpcmpneqb   k1, xmm0, xmm1
    vmovupd     zmm2, [rdi]
    vpcompressq zmm3{k1}{z}, zmm2
    vmovupd     [rdx + r9 * 8], zmm3
    kmovb       r8d, k1
    popcnt      r8d, r8d
    add         r9, r8
    add         rsi, 8
    add         rdi, 64
    sub         ecx, 8
    cmp         ecx, 8
    jae         .Lgroup

.Ltail:
    test    ecx, ecx
    jz      .Ldone
.Lone:
    mov     rax, [rdi]
    mov     [rdx + r9 * 8], rax
    xor     eax, eax
    cmp     byte ptr [rsi], 0
    setne   al
    add     r9, rax
    add     rdi, 8
    inc     rsi
    dec     ecx
    jnz     .Lone
.Ldone:
    mov     rax, r9
    vzeroupper
    ret
.size compress_f64, .-compress_f64

.section .note.GNU-stack,"",@progbits
