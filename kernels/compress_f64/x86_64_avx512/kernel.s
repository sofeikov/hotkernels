.intel_syntax noprefix
# size_t compress_f64(const double *x, const bool *mask, double *out, size_t n);
#
# rdi = x, rsi = mask, rdx = out, rcx = n. Copies x[i] to out wherever mask[i]
# is not zero, in order, and returns how many were copied. `out` is a scratch
# buffer of n elements: stores may land anywhere inside it, and only the
# returned count of elements has to be right.
#
# AVX-512 (x86-64-v4) version. Thirty-two mask bytes are compared against zero
# in one `vpcmpneqb` into a 32-bit opmask register. Each 8-element group uses
# `vpcompressq` in register form followed by a full 64-byte unaligned store at
# the write position, which advances by `popcnt` of the group's 8 mask bits.
# Because the write position never exceeds the read position, a full 64-byte
# store stays inside `out[0..n)`.
#
# A block of 32 with at most SPARSE_MAX selected elements uses `tzcnt` and
# `blsr` to copy the selected elements with scalar 8-byte stores, matching the
# AVX2 sparse fast path.
#
# Paths, by what is left:
#   32 or more  blocks of 32: one 32-bit mask, sparse scalar or four vpcompressq
#   8..31       one vpcompressq per 8 elements
#   1..7        one element at a time

# A block of 32 with more selected elements than this uses vpcompressq.
.set SPARSE_MAX, 4

.text
.globl compress_f64
.type compress_f64, @function
.p2align 4
compress_f64:
    xor     r9d, r9d                    # elements written
    vpxor   xmm0, xmm0, xmm0
    mov     r11, rcx
    shr     r11, 5                      # blocks of 32
    jz      .Lgroups
.p2align 6
.Lblock:
    vpcmpneqb k1, ymm0, ymmword ptr [rsi]
    kmovd   eax, k1
    test    eax, eax
    jz      .Lnext_block
    popcnt  r10d, eax
    cmp     r10d, SPARSE_MAX
    ja      .Ldense
    # Sparse block: fixed SPARSE_MAX scalar copies. Bit 31 guarantees tzcnt
    # always returns an index in 0..31 inside the current block.
    bts     eax, 31
    tzcnt   r8d, eax
    blsr    eax, eax
    mov     r8, [rdi + r8 * 8]
    mov     [rdx + r9 * 8], r8
    bts     eax, 31
    tzcnt   r8d, eax
    blsr    eax, eax
    mov     r8, [rdi + r8 * 8]
    mov     [rdx + r9 * 8 + 8], r8
    bts     eax, 31
    tzcnt   r8d, eax
    blsr    eax, eax
    mov     r8, [rdi + r8 * 8]
    mov     [rdx + r9 * 8 + 16], r8
    bts     eax, 31
    tzcnt   r8d, eax
    blsr    eax, eax
    mov     r8, [rdi + r8 * 8]
    mov     [rdx + r9 * 8 + 24], r8
    add     r9, r10
.Lnext_block:
    add     rsi, 32
    add     rdi, 256
    dec     r11
    jnz     .Lblock
    jmp     .Lgroups

.p2align 4
.Ldense:
    kshiftrd k2, k1, 8
    kshiftrd k3, k1, 16
    kshiftrd k4, k1, 24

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

    vmovupd [rdx + r9 * 8], zmm4
    shr     eax, 8
    movzx   r8d, al
    popcnt  r8d, r8d
    add     r9, r8

    vmovupd [rdx + r9 * 8], zmm6
    shr     eax, 8
    movzx   r8d, al
    popcnt  r8d, r8d
    add     r9, r8

    vmovupd [rdx + r9 * 8], zmm8
    shr     eax, 8
    popcnt  eax, eax
    add     r9, rax

    add     rsi, 32
    add     rdi, 256
    dec     r11
    jnz     .Lblock

.Lgroups:
    and     ecx, 31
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
