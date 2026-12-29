.intel_syntax noprefix
# size_t compress_u8(const uint8_t *x, const bool *mask, uint8_t *out, size_t n);
#
# rdi = x, rsi = mask, rdx = out, rcx = n. Copies x[i] to out wherever mask[i]
# is not zero, in order, and returns how many were copied. `out` is a scratch
# buffer of n elements: stores may land anywhere inside it, and only the
# returned count of elements has to be right. Serves uint8, int8 and bool by
# their bits.
#
# AVX-512 + AVX512-VBMI2 version. Sixty-four elements are processed per
# iteration: one `vpcmpneqb` builds a 64-bit opmask, `vpcompressb` compacts
# all 64 bytes in a single register instruction, and a 64-byte unaligned store
# writes them at the output position. Any non-zero mask byte is treated as true.
#
# Paths, by what is left:
#   64 or more  blocks of 64 via vpcompressb zmm
#   32..63      one vpcompressb ymm
#   16..31      one vpcompressb xmm
#   1..15       one element at a time

.text
.globl compress_u8
.type compress_u8, @function
.p2align 4
compress_u8:
    xor     r9d, r9d                    # elements written
    vpxor   xmm0, xmm0, xmm0
    mov     r11, rcx
    shr     r11, 6                      # blocks of 64
    jz      .Lrem32
.p2align 6
.Lblock:
    vpcmpneqb   k1, zmm0, zmmword ptr [rsi]
    vmovdqu8    zmm1, zmmword ptr [rdi]
    vpcompressb zmm2{k1}{z}, zmm1
    vmovdqu8    zmmword ptr [rdx + r9], zmm2
    kmovq       rax, k1
    popcnt      rax, rax
    add         r9, rax
    add         rsi, 64
    add         rdi, 64
    dec         r11
    jnz         .Lblock

.Lrem32:
    and     ecx, 63
    cmp     ecx, 32
    jb      .Lrem16
    vpcmpneqb   k1, ymm0, ymmword ptr [rsi]
    vmovdqu8    ymm1, ymmword ptr [rdi]
    vpcompressb ymm2{k1}{z}, ymm1
    vmovdqu8    ymmword ptr [rdx + r9], ymm2
    kmovd       eax, k1
    popcnt      eax, eax
    add         r9, rax
    add         rsi, 32
    add         rdi, 32
    sub         ecx, 32

.Lrem16:
    cmp     ecx, 16
    jb      .Ltail
    vpcmpneqb   k1, xmm0, xmmword ptr [rsi]
    vmovdqu8    xmm1, xmmword ptr [rdi]
    vpcompressb xmm2{k1}{z}, xmm1
    vmovdqu8    xmmword ptr [rdx + r9], xmm2
    kmovw       eax, k1
    popcnt      eax, eax
    add         r9, rax
    add         rsi, 16
    add         rdi, 16
    sub         ecx, 16

.Ltail:
    test    ecx, ecx
    jz      .Ldone
.Lone:
    movzx   eax, byte ptr [rdi]
    mov     [rdx + r9], al
    xor     eax, eax
    cmp     byte ptr [rsi], 0
    setne   al
    add     r9, rax
    inc     rdi
    inc     rsi
    dec     ecx
    jnz     .Lone
.Ldone:
    mov     rax, r9
    vzeroupper
    ret
.size compress_u8, .-compress_u8

.section .note.GNU-stack,"",@progbits
