.intel_syntax noprefix
# size_t compress_i16(const int16_t *x, const bool *mask, int16_t *out, size_t n);
#
# rdi = x, rsi = mask, rdx = out, rcx = n. Copies x[i] to out wherever mask[i]
# is not zero, in order, and returns how many were copied. `out` is a scratch
# buffer of n elements: stores may land anywhere inside it, and only the
# returned count of elements has to be right. Serves int16 and uint16 by
# their bits.
#
# AVX-512 + AVX512-VBMI2 version. Sixty-four mask bytes are compared against
# zero in one `vpcmpneqb` into a 64-bit opmask. Two 32-element `vpcompressw`
# instructions compact the two 64-byte halves of `x`, storing 64 bytes per
# half at the write position. Any non-zero mask byte is treated as true.
#
# Paths, by what is left:
#   64 or more  blocks of 64: one 64-bit mask, two vpcompressw zmm
#   32..63      one vpcompressw zmm
#   16..31      one vpcompressw ymm
#   8..15       one vpcompressw xmm
#   1..7        one element at a time

.text
.globl compress_i16
.type compress_i16, @function
.p2align 4
compress_i16:
    xor     r9d, r9d                    # elements written
    vpxor   xmm0, xmm0, xmm0
    mov     r11, rcx
    shr     r11, 6                      # blocks of 64
    jz      .Lrem32
.p2align 6
.Lblock:
    vpcmpneqb   k1, zmm0, zmmword ptr [rsi]
    kshiftrq    k2, k1, 32
    vmovdqu16   zmm1, zmmword ptr [rdi]
    vmovdqu16   zmm3, zmmword ptr [rdi + 64]
    vpcompressw zmm2{k1}{z}, zmm1
    vpcompressw zmm4{k2}{z}, zmm3
    kmovq       rax, k1

    vmovdqu16   zmmword ptr [rdx + r9 * 2], zmm2
    mov         r8d, eax
    popcnt      r8d, r8d
    add         r9, r8

    vmovdqu16   zmmword ptr [rdx + r9 * 2], zmm4
    shr         rax, 32
    popcnt      eax, eax
    add         r9, rax

    add     rsi, 64
    add     rdi, 128
    dec     r11
    jnz     .Lblock

.Lrem32:
    and     ecx, 63
    cmp     ecx, 32
    jb      .Lrem16
    vpcmpneqb   k1, ymm0, ymmword ptr [rsi]
    vmovdqu16   zmm1, zmmword ptr [rdi]
    vpcompressw zmm2{k1}{z}, zmm1
    vmovdqu16   zmmword ptr [rdx + r9 * 2], zmm2
    kmovd       eax, k1
    popcnt      eax, eax
    add         r9, rax
    add         rsi, 32
    add         rdi, 64
    sub         ecx, 32

.Lrem16:
    cmp     ecx, 16
    jb      .Lrem8
    vpcmpneqb   k1, xmm0, xmmword ptr [rsi]
    vmovdqu16   ymm1, ymmword ptr [rdi]
    vpcompressw ymm2{k1}{z}, ymm1
    vmovdqu16   ymmword ptr [rdx + r9 * 2], ymm2
    kmovw       eax, k1
    popcnt      eax, eax
    add         r9, rax
    add         rsi, 16
    add         rdi, 32
    sub         ecx, 16

.Lrem8:
    cmp     ecx, 8
    jb      .Ltail
    vmovq       xmm1, qword ptr [rsi]
    vpcmpneqb   k1, xmm0, xmm1
    vmovdqu16   xmm2, xmmword ptr [rdi]
    vpcompressw xmm3{k1}{z}, xmm2
    vmovdqu16   xmmword ptr [rdx + r9 * 2], xmm3
    kmovb       eax, k1
    popcnt      eax, eax
    add         r9, rax
    add         rsi, 8
    add         rdi, 16
    sub         ecx, 8

.Ltail:
    test    ecx, ecx
    jz      .Ldone
.Lone:
    movzx   eax, word ptr [rdi]
    mov     [rdx + r9 * 2], ax
    xor     eax, eax
    cmp     byte ptr [rsi], 0
    setne   al
    add     r9, rax
    add     rdi, 2
    inc     rsi
    dec     ecx
    jnz     .Lone
.Ldone:
    mov     rax, r9
    vzeroupper
    ret
.size compress_i16, .-compress_i16

.section .note.GNU-stack,"",@progbits
