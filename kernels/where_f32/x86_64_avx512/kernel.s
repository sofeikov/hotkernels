.intel_syntax noprefix
# void where_f32(const bool *c, const float *a, const float *b, float *out, size_t n);
#
# rdi = c, rsi = a, rdx = b, rcx = out, r8 = n. out[i] = c[i] ? a[i] : b[i].
#
# AVX-512 (x86-64-v4) version. Elements are selected with `vblendmps`, which
# copies the bits of `a` or `b` without arithmetic or exception side effects:
# NaN payloads, signalling NaNs, and signed zeros pass through unchanged. Any
# non-zero byte of `c` is true via `vpcmpneqb`.
#
# Sixty-four elements are one block (256 bytes of a, b, out): one `vpcmpneqb`
# builds a 64-bit opmask, and four `vblendmps` select four 16-element `zmm`
# vectors. For large arrays, `out` is aligned to 64 bytes and stores switch to
# non-temporal `vmovntps` past STREAM_MIN_N elements.
#
# Paths, by n:
#   STREAM_MIN_N or more  blocks of 64 with non-temporal stores (if out is 4B-aligned)
#   64 or more            blocks of 64, last block overlapping the end
#   16..63                groups of 16, last group overlapping the end
#   8..15                 two groups of 8 (ymm), second overlapping the end
#   4..7                  two groups of 4 (xmm), second overlapping the end
#   1..3                  one element at a time, with a conditional move

.set BLOCK_N, 64
# Up to 15 elements to reach a 64-byte boundary plus one 64-element block.
.set ALIGN_MIN, 80
.set PREFETCH_BYTES, 1024
# 24 MiB of float32 output.
.set STREAM_MIN_N, 6 * 1024 * 1024

.macro BLOCK c, a, b, o, store=vmovups
    vpcmpneqb k1, zmm0, zmmword ptr [\c]
    kshiftrq k2, k1, 16
    kshiftrq k3, k1, 32
    kshiftrq k4, k1, 48

    vmovups   zmm1, [\b]
    vmovups   zmm2, [\b + 64]
    vmovups   zmm3, [\b + 128]
    vmovups   zmm4, [\b + 192]
    vblendmps zmm1{k1}, zmm1, [\a]
    vblendmps zmm2{k2}, zmm2, [\a + 64]
    vblendmps zmm3{k3}, zmm3, [\a + 128]
    vblendmps zmm4{k4}, zmm4, [\a + 192]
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
    vmovups   zmm2, [rdx + \i * 4]
    vblendmps zmm2{k1}, zmm2, [rsi + \i * 4]
    vmovups   [rcx + \i * 4], zmm2
.endm

.macro GROUP8 i
    vmovq     xmm1, qword ptr [rdi + \i]
    vpcmpneqb k1, xmm0, xmm1
    vmovups   ymm2, [rdx + \i * 4]
    vblendmps ymm2{k1}, ymm2, [rsi + \i * 4]
    vmovups   [rcx + \i * 4], ymm2
.endm

.macro GROUP4 i
    vmovd     xmm1, dword ptr [rdi + \i]
    vpcmpneqb k1, xmm0, xmm1
    vmovups   xmm2, [rdx + \i * 4]
    vblendmps xmm2{k1}, xmm2, [rsi + \i * 4]
    vmovups   [rcx + \i * 4], xmm2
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
    lea     r8, [r10 - (PREFETCH_BYTES + 256) / 4]
    cmp     rdi, r8
    jae     .Lblock
.p2align 6
.Lfetchblock:
    prefetcht0 [rsi + PREFETCH_BYTES]
    prefetcht0 [rsi + PREFETCH_BYTES + 64]
    prefetcht0 [rsi + PREFETCH_BYTES + 128]
    prefetcht0 [rsi + PREFETCH_BYTES + 192]
    prefetcht0 [rdx + PREFETCH_BYTES]
    prefetcht0 [rdx + PREFETCH_BYTES + 64]
    prefetcht0 [rdx + PREFETCH_BYTES + 128]
    prefetcht0 [rdx + PREFETCH_BYTES + 192]
    BLOCK   rdi, rsi, rdx, rcx
    add     rdi, BLOCK_N
    add     rsi, 256
    add     rdx, 256
    add     rcx, 256
    cmp     rdi, r8
    jb      .Lfetchblock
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
    BLOCK   rdi, rsi, rdx, rcx, vmovntps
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
