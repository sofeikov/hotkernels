.intel_syntax noprefix
# size_t nonzero_bool(const bool *mask, int64_t *out, size_t n);
#
# rdi = mask, rsi = out, rdx = n. Writes the index of every mask byte that is
# not zero to out, ascending, and returns how many. `out` is a scratch buffer
# of n elements: stores may land anywhere inside it, and only the returned
# count of indices has to be right.
#
# AVX-512 (x86-64-v4) version. Sixty-four mask bytes are compared against zero
# in one `vpcmpneqb` into a 64-bit opmask. Eight precomputed `zmm` index
# vectors (`zmm10..zmm17`) hold the 64 consecutive indices of the current
# block; eight `vpcompressq` instructions compact them directly to `zmm20..27`
# without a lookup table or intra-block index additions. All eight index
# vectors advance by 64 at the end of each block.
#
# A block of 64 with at most SPARSE_MAX true elements takes `tzcnt` and `blsr`
# scalar stores instead, skipping vector stores on sparse masks.
#
# Paths, by what is left:
#   64 or more  blocks of 64: one 64-bit mask, sparse scalar or eight vpcompressq
#   8..63       one vpcompressq per 8 elements
#   1..7        one element at a time

.section .rodata
.p2align 6
.Liota:
    .quad 0, 1, 2, 3, 4, 5, 6, 7
.Leight:
    .quad 8
.Lsixtyfour:
    .quad 64

# A block of 64 with more true elements than this uses vpcompressq.
.set SPARSE_MAX, 4

.text
.globl nonzero_bool
.type nonzero_bool, @function
.p2align 4
nonzero_bool:
    xor     r9d, r9d                    # indices written
    vpxor   xmm0, xmm0, xmm0
    mov     r10, rdx
    and     r10, -64                    # where the blocks end
    jz      .Lgroups_init

    vmovdqa64    zmm10, zmmword ptr [rip + .Liota]
    vpbroadcastq zmm8, qword ptr [rip + .Leight]
    vpbroadcastq zmm9, qword ptr [rip + .Lsixtyfour]
    vpaddq  zmm11, zmm10, zmm8
    vpaddq  zmm12, zmm11, zmm8
    vpaddq  zmm13, zmm12, zmm8
    vpaddq  zmm14, zmm13, zmm8
    vpaddq  zmm15, zmm14, zmm8
    vpaddq  zmm16, zmm15, zmm8
    vpaddq  zmm17, zmm16, zmm8
    xor     r11d, r11d                  # index of the block's first element
.p2align 6
.Lblock:
    vpcmpneqb k1, zmm0, zmmword ptr [rdi + r11]
    kmovq   rax, k1
    test    rax, rax
    jz      .Lnext_block
    popcnt  rcx, rax
    cmp     rcx, SPARSE_MAX
    ja      .Ldense
    # Sparse block: fixed SPARSE_MAX scalar stores. Past the last set bit,
    # tzcnt returns 64 and the store lands at or past the final write count.
    tzcnt   r8, rax
    blsr    rax, rax
    add     r8, r11
    mov     [rsi + r9 * 8], r8
    tzcnt   r8, rax
    blsr    rax, rax
    add     r8, r11
    mov     [rsi + r9 * 8 + 8], r8
    tzcnt   r8, rax
    blsr    rax, rax
    add     r8, r11
    mov     [rsi + r9 * 8 + 16], r8
    tzcnt   r8, rax
    blsr    rax, rax
    add     r8, r11
    mov     [rsi + r9 * 8 + 24], r8
    add     r9, rcx
.Lnext_block:
    vpaddq  zmm10, zmm10, zmm9
    vpaddq  zmm11, zmm11, zmm9
    vpaddq  zmm12, zmm12, zmm9
    vpaddq  zmm13, zmm13, zmm9
    vpaddq  zmm14, zmm14, zmm9
    vpaddq  zmm15, zmm15, zmm9
    vpaddq  zmm16, zmm16, zmm9
    vpaddq  zmm17, zmm17, zmm9
    add     r11, 64
    cmp     r11, r10
    jne     .Lblock
    jmp     .Lgroups

.p2align 4
.Ldense:
    kshiftrq k2, k1, 8
    kshiftrq k3, k1, 16
    kshiftrq k4, k1, 24
    kshiftrq k5, k1, 32
    kshiftrq k6, k1, 40
    kshiftrq k7, k1, 48

    vpcompressq zmm20{k1}{z}, zmm10
    vpcompressq zmm21{k2}{z}, zmm11
    vpcompressq zmm22{k3}{z}, zmm12
    vpcompressq zmm23{k4}{z}, zmm13
    vpcompressq zmm24{k5}{z}, zmm14
    vpcompressq zmm25{k6}{z}, zmm15
    vpcompressq zmm26{k7}{z}, zmm16
    kshiftrq    k1, k1, 56
    vpcompressq zmm27{k1}{z}, zmm17

    vmovdqu64 [rsi + r9 * 8], zmm20
    movzx   r8d, al
    popcnt  r8d, r8d
    add     r9, r8

    shr     rax, 8
    vmovdqu64 [rsi + r9 * 8], zmm21
    movzx   r8d, al
    popcnt  r8d, r8d
    add     r9, r8

    shr     rax, 8
    vmovdqu64 [rsi + r9 * 8], zmm22
    movzx   r8d, al
    popcnt  r8d, r8d
    add     r9, r8

    shr     rax, 8
    vmovdqu64 [rsi + r9 * 8], zmm23
    movzx   r8d, al
    popcnt  r8d, r8d
    add     r9, r8

    shr     rax, 8
    vmovdqu64 [rsi + r9 * 8], zmm24
    movzx   r8d, al
    popcnt  r8d, r8d
    add     r9, r8

    shr     rax, 8
    vmovdqu64 [rsi + r9 * 8], zmm25
    movzx   r8d, al
    popcnt  r8d, r8d
    add     r9, r8

    shr     rax, 8
    vmovdqu64 [rsi + r9 * 8], zmm26
    movzx   r8d, al
    popcnt  r8d, r8d
    add     r9, r8

    shr     rax, 8
    vmovdqu64 [rsi + r9 * 8], zmm27
    popcnt  eax, eax
    add     r9, rax

    vpaddq  zmm10, zmm10, zmm9
    vpaddq  zmm11, zmm11, zmm9
    vpaddq  zmm12, zmm12, zmm9
    vpaddq  zmm13, zmm13, zmm9
    vpaddq  zmm14, zmm14, zmm9
    vpaddq  zmm15, zmm15, zmm9
    vpaddq  zmm16, zmm16, zmm9
    vpaddq  zmm17, zmm17, zmm9
    add     r11, 64
    cmp     r11, r10
    jne     .Lblock
    jmp     .Lgroups

.Lgroups_init:
    xor     r11d, r11d
    vmovdqa64    zmm10, zmmword ptr [rip + .Liota]
    vpbroadcastq zmm8, qword ptr [rip + .Leight]
.Lgroups:
    add     rdi, r11
    mov     ecx, edx
    and     ecx, 63                     # elements left
    cmp     ecx, 8
    jb      .Ltail
.Lgroup:
    vmovq       xmm1, qword ptr [rdi]
    vpcmpneqb   k1, xmm0, xmm1
    vpcompressq zmm20{k1}{z}, zmm10
    vmovdqu64   [rsi + r9 * 8], zmm20
    kmovb       r8d, k1
    popcnt      r8d, r8d
    add         r9, r8
    vpaddq      zmm10, zmm10, zmm8
    add         rdi, 8
    sub         ecx, 8
    cmp         ecx, 8
    jae         .Lgroup

.Ltail:
    test    ecx, ecx
    jz      .Ldone
    mov     r8, rdx
    sub     r8, rcx                     # index of the next element
.Lone:
    mov     [rsi + r9 * 8], r8
    xor     eax, eax
    cmp     byte ptr [rdi], 0
    setne   al
    add     r9, rax
    inc     r8
    inc     rdi
    dec     ecx
    jnz     .Lone
.Ldone:
    mov     rax, r9
    vzeroupper
    ret
.size nonzero_bool, .-nonzero_bool

.section .note.GNU-stack,"",@progbits
