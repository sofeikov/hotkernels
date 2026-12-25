.intel_syntax noprefix
# size_t compress_f32(const float *x, const bool *mask, float *out, size_t n);
#
# rdi = x, rsi = mask, rdx = out, rcx = n. Copies x[i] to out wherever mask[i]
# is not zero, in order, and returns how many were copied. `out` is a scratch
# buffer of n elements: stores may land anywhere inside it, and only the
# returned count of elements has to be right.
#
# AVX-512 (x86-64-v4) version. Sixty-four mask bytes are compared against zero
# in one `vpcmpneqb` into a 64-bit opmask register. Each 16-element group uses
# `vpcompressd` in register form followed by a full 64-byte unaligned store at
# the write position, which advances by `popcnt` of the group's 16 mask bits.
# Because the write position never exceeds the read position, a full 64-byte
# store stays inside `out[0..n)`.
#
# On a block of 64 with at most SPARSE_MAX selected elements, `tzcnt` and
# `blsr` copy the selected elements one scalar store at a time, avoiding four
# 64-byte loads and stores when few elements are selected.
#
# Paths, by what is left:
#   64 or more  blocks of 64: one 64-bit mask, sparse scalar or four vpcompressd
#   16..63      one vpcompressd per 16 elements
#   1..15       one element at a time

# A block of 64 with more selected elements than this uses vpcompressd.
.set SPARSE_MAX, 4

.macro COMPRESS16 xoff, kreg
    vmovups     zmm1, [rdi + \xoff]
    vpcompressd zmm2{\kreg}{z}, zmm1
    vmovups     [rdx + r9 * 4], zmm2
.endm

.text
.globl compress_f32
.type compress_f32, @function
.p2align 4
compress_f32:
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
    # Sparse block: copy at most SPARSE_MAX selected elements with scalar
    # stores. Setting bit 63 ensures tzcnt always yields an in-block index
    # (0..63); extra copies land at or past the final write count.
    bts     rax, 63
    tzcnt   r8, rax
    blsr    rax, rax
    mov     r8d, [rdi + r8 * 4]
    mov     [rdx + r9 * 4], r8d
    bts     rax, 63
    tzcnt   r8, rax
    blsr    rax, rax
    mov     r8d, [rdi + r8 * 4]
    mov     [rdx + r9 * 4 + 4], r8d
    bts     rax, 63
    tzcnt   r8, rax
    blsr    rax, rax
    mov     r8d, [rdi + r8 * 4]
    mov     [rdx + r9 * 4 + 8], r8d
    bts     rax, 63
    tzcnt   r8, rax
    blsr    rax, rax
    mov     r8d, [rdi + r8 * 4]
    mov     [rdx + r9 * 4 + 12], r8d
    add     r9, r10
.Lnext_block:
    add     rsi, 64
    add     rdi, 256
    dec     r11
    jnz     .Lblock
    jmp     .Lgroups

.p2align 4
.Ldense:
    kshiftrq k2, k1, 16
    kshiftrq k3, k1, 32
    kshiftrq k4, k1, 48

    vmovups     zmm1, [rdi]
    vmovups     zmm3, [rdi + 64]
    vmovups     zmm5, [rdi + 128]
    vmovups     zmm7, [rdi + 192]
    vpcompressd zmm2{k1}{z}, zmm1
    vpcompressd zmm4{k2}{z}, zmm3
    vpcompressd zmm6{k3}{z}, zmm5
    vpcompressd zmm8{k4}{z}, zmm7

    vmovups [rdx + r9 * 4], zmm2
    movzx   r8d, ax
    popcnt  r8d, r8d
    add     r9, r8

    shr     rax, 16
    vmovups [rdx + r9 * 4], zmm4
    movzx   r8d, ax
    popcnt  r8d, r8d
    add     r9, r8

    shr     rax, 16
    vmovups [rdx + r9 * 4], zmm6
    movzx   r8d, ax
    popcnt  r8d, r8d
    add     r9, r8

    shr     rax, 16
    vmovups [rdx + r9 * 4], zmm8
    popcnt  eax, eax
    add     r9, rax

    add     rsi, 64
    add     rdi, 256
    dec     r11
    jnz     .Lblock

.Lgroups:
    and     ecx, 63
    cmp     ecx, 16
    jb      .Ltail
.Lgroup:
    vpcmpneqb k1, xmm0, xmmword ptr [rsi]
    COMPRESS16 0, k1
    kmovw   r8d, k1
    popcnt  r8d, r8d
    add     r9, r8
    add     rsi, 16
    add     rdi, 64
    sub     ecx, 16
    cmp     ecx, 16
    jae     .Lgroup

.Ltail:
    test    ecx, ecx
    jz      .Ldone
.Lone:
    mov     eax, [rdi]
    mov     [rdx + r9 * 4], eax
    xor     eax, eax
    cmp     byte ptr [rsi], 0
    setne   al
    add     r9, rax
    add     rdi, 4
    inc     rsi
    dec     ecx
    jnz     .Lone
.Ldone:
    mov     rax, r9
    vzeroupper
    ret
.size compress_f32, .-compress_f32

.section .note.GNU-stack,"",@progbits
