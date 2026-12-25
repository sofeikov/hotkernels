.intel_syntax noprefix
# void where_f32(const bool *c, const float *a, const float *b, float *out, size_t n);
#
# rdi = c, rsi = a, rdx = b, rcx = out, r8 = n. out[i] = c[i] ? a[i] : b[i].
#
# AVX-512 (x86-64-v4) version. Elements are selected with `vpblendmd`, which
# copies the raw 32-bit patterns of `a` or `b` without arithmetic or exception
# side effects: NaN payloads, signalling NaNs, and signed zeros pass through
# unchanged. Any non-zero byte of `c` is true via `vpcmpneqb`.
#
# Sixty-four elements are one block (256 bytes of a, b, out): one `vpcmpneqb`
# builds a 64-bit opmask, and four `vpblendmd` select four 16-element `zmm`
# vectors. For large arrays, `out` is aligned to 64 bytes and stores switch to
# non-temporal `vmovntdq` past STREAM_MIN_N elements.
#
# Paths, by n:
#   STREAM_MIN_N or more  blocks of 64 with non-temporal stores (if out is 4B-aligned)
#   64 or more            blocks of 64, last block overlapping the end
#   16..63                groups of 16, last group overlapping the end
#   8..15                 two groups of 8 (ymm), second overlapping the end
#   4..7                  two groups of 4 (xmm), second overlapping the end
#   1..3                  one element at a time, with a conditional move

.set BLOCK_N, 64
# From this many elements out is brought to a 64-byte boundary.
.set ALIGN_MIN, 256
# 24 MiB of float32 output.
.set STREAM_MIN_N, 6 * 1024 * 1024

.macro BLOCK c, a, b, o, store=vmovdqu32
    vpcmpneqb k1, zmm0, zmmword ptr [\c]
    kshiftrq k2, k1, 16
    kshiftrq k3, k1, 32
    kshiftrq k4, k1, 48

    vmovdqu32 zmm1, [\b]
    vmovdqu32 zmm2, [\b + 64]
    vmovdqu32 zmm3, [\b + 128]
    vmovdqu32 zmm4, [\b + 192]
    vmovdqu32 zmm5, [\a]
    vmovdqu32 zmm6, [\a + 64]
    vmovdqu32 zmm7, [\a + 128]
    vmovdqu32 zmm8, [\a + 192]
    vpblendmd zmm1{k1}, zmm1, zmm5
    vpblendmd zmm2{k2}, zmm2, zmm6
    vpblendmd zmm3{k3}, zmm3, zmm7
    vpblendmd zmm4{k4}, zmm4, zmm8
    \store    [\o], zmm1
    \store    [\o + 64], zmm2
    \store    [\o + 128], zmm3
    \store    [\o + 192], zmm4
.endm

.macro ALIGN
    mov     r8d, ecx
    neg     r8d
    and     r8d, 60                     # bytes until out is a multiple of 64
    add     rsi, r8
    add     rdx, r8
    add     rcx, r8
    shr     r8d, 2                      # the same in elements
    add     rdi, r8
.endm

.macro GROUP16 i
    vmovdqu   xmm1, xmmword ptr [rdi + \i]
    vpcmpneqb k1, xmm0, xmm1
    vmovdqu32 zmm2, [rdx + \i * 4]
    vpblendmd zmm2{k1}, zmm2, [rsi + \i * 4]
    vmovdqu32 [rcx + \i * 4], zmm2
.endm

.macro GROUP8 i
    vmovq     xmm1, qword ptr [rdi + \i]
    vpcmpneqb k1, xmm0, xmm1
    vmovdqu32 ymm2, [rdx + \i * 4]
    vpblendmd ymm2{k1}, ymm2, [rsi + \i * 4]
    vmovdqu32 [rcx + \i * 4], ymm2
.endm

.macro GROUP4 i
    vmovd     xmm1, dword ptr [rdi + \i]
    vpcmpneqb k1, xmm0, xmm1
    vmovdqu32 xmm2, [rdx + \i * 4]
    vpblendmd xmm2{k1}, xmm2, [rsi + \i * 4]
    vmovdqu32 [rcx + \i * 4], xmm2
.endm

.text
.globl where_f32
.type where_f32, @function
.p2align 4
where_f32:
    cmp     r8, BLOCK_N
    jb      .Lshort
    vpxor   xmm0, xmm0, xmm0
    lea     r10, [rdi + r8 - BLOCK_N]
    lea     r11, [rsi + r8 * 4 - 256]
    lea     rax, [rdx + r8 * 4 - 256]
    lea     r9, [rcx + r8 * 4 - 256]
    cmp     r8, ALIGN_MIN
    jb      .Lfew
    GROUP16 0                           # first 16 elements, wherever out is
    cmp     r8, STREAM_MIN_N
    jae     .Lstream
    ALIGN
.p2align 6
.Lblock:
    BLOCK   rdi, rsi, rdx, rcx
    add     rdi, BLOCK_N
    add     rsi, 256
    add     rdx, 256
    add     rcx, 256
    cmp     rdi, r10
    jb      .Lblock
.Llast:
    BLOCK   r10, r11, rax, r9
    vzeroupper
    ret

.Lfew:
    cmp     rdi, r10
    jb      .Lblock
    jmp     .Llast

.Lstream:
    ALIGN
    test    cl, 3
    jnz     .Lblock
.p2align 6
.Lstreamblock:
    BLOCK   rdi, rsi, rdx, rcx, vmovntdq
    add     rdi, BLOCK_N
    add     rsi, 256
    add     rdx, 256
    add     rcx, 256
    cmp     rdi, r10
    jb      .Lstreamblock
    sfence
    jmp     .Llast

.Lshort:
    xor     eax, eax
    cmp     r8, 16
    jb      .Llt16
    vpxor   xmm0, xmm0, xmm0
    lea     r9, [r8 - 16]
    test    r9, r9
    jz      .Llastgroup
.Lgroup:
    GROUP16 rax
    add     rax, 16
    cmp     rax, r9
    jb      .Lgroup
.Llastgroup:
    GROUP16 r9
    vzeroupper
    ret

.Llt16:
    cmp     r8, 8
    jb      .Llt8
    vpxor   xmm0, xmm0, xmm0
    GROUP8  rax
    lea     r9, [r8 - 8]
    GROUP8  r9
    vzeroupper
    ret

.Llt8:
    cmp     r8, 4
    jb      .Ltail
    vpxor   xmm0, xmm0, xmm0
    GROUP4  rax
    lea     r9, [r8 - 4]
    GROUP4  r9
    ret

.Ltail:
    test    r8, r8
    jz      .Ldone
.Lone:
    mov     r9d, [rdx + rax * 4]
    cmp     byte ptr [rdi + rax], 0
    cmovne  r9d, [rsi + rax * 4]
    mov     [rcx + rax * 4], r9d
    inc     rax
    cmp     rax, r8
    jb      .Lone
.Ldone:
    ret
.size where_f32, .-where_f32

.section .note.GNU-stack,"",@progbits
