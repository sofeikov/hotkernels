.intel_syntax noprefix
# void where_f64(const bool *c, const double *a, const double *b, double *out, size_t n);
#
# rdi = c, rsi = a, rdx = b, rcx = out, r8 = n. out[i] = c[i] ? a[i] : b[i].
#
# AVX-512 (x86-64-v4) version. Elements are selected with `vblendmpd`, which
# copies the bits of `a` or `b` without arithmetic or exception side effects:
# NaN payloads, signalling NaNs, and signed zeros pass through unchanged. Any
# non-zero byte of `c` is true via `vpcmpneqb`.
#
# Sixty-four elements are one block (512 bytes of a, b, out): one `vpcmpneqb`
# builds a 64-bit opmask, and eight `vblendmpd` select eight 8-element `zmm`
# vectors. For large arrays, `out` is aligned to 64 bytes and stores switch to
# non-temporal `vmovntdq` past STREAM_MIN_N elements.
#
# Paths, by n:
#   STREAM_MIN_N or more  blocks of 64 with non-temporal stores (if out is 8B-aligned)
#   64 or more            blocks of 64, last block overlapping the end
#   8..63                 groups of 8, last group overlapping the end
#   1..7                  one element at a time, with a conditional move

# From this many elements out is brought to a 64-byte boundary: up to 7
# elements to align plus one 64-element block.
.set ALIGN_MIN, 80
# Prefetch distance for aligned blocks, in bytes.
.set PREFETCH_BYTES, 1024
# From this many elements stores bypass the caches (24 MiB of output).
.set STREAM_MIN_N, 3 * 1024 * 1024

.macro SELECT_ZMM k, dst, a, b, o, off, store=vmovupd
    \store  [\o + \off], \dst
.endm

.macro BLOCK c, a, b, o, store=vmovupd
    vpcmpneqb k1, zmm0, zmmword ptr [\c]
    kshiftrq k2, k1, 8
    kshiftrq k3, k1, 16
    kshiftrq k4, k1, 24
    kshiftrq k5, k1, 32
    kshiftrq k6, k1, 40
    kshiftrq k7, k1, 48

    vmovupd   zmm1, [\b]
    vmovupd   zmm2, [\b + 64]
    vmovupd   zmm3, [\b + 128]
    vmovupd   zmm4, [\b + 192]
    vblendmpd zmm1{k1}, zmm1, [\a]
    vblendmpd zmm2{k2}, zmm2, [\a + 64]
    vblendmpd zmm3{k3}, zmm3, [\a + 128]
    vblendmpd zmm4{k4}, zmm4, [\a + 192]
    \store    [\o], zmm1
    \store    [\o + 64], zmm2
    \store    [\o + 128], zmm3
    \store    [\o + 192], zmm4

    kshiftrq  k1, k1, 56
    vmovupd   zmm5, [\b + 256]
    vmovupd   zmm6, [\b + 320]
    vmovupd   zmm7, [\b + 384]
    vmovupd   zmm8, [\b + 448]
    vblendmpd zmm5{k5}, zmm5, [\a + 256]
    vblendmpd zmm6{k6}, zmm6, [\a + 320]
    vblendmpd zmm7{k7}, zmm7, [\a + 384]
    vblendmpd zmm8{k1}, zmm8, [\a + 448]
    \store    [\o + 256], zmm5
    \store    [\o + 320], zmm6
    \store    [\o + 384], zmm7
    \store    [\o + 448], zmm8
.endm

.macro ALIGN
    mov     r8d, ecx
    neg     r8d
    and     r8d, 56                     # bytes until out is a multiple of 64
    add     rsi, r8
    add     rdx, r8
    add     rcx, r8
    shr     r8d, 3                      # the same in elements
    add     rdi, r8
.endm

.macro GROUP i
    vmovq     xmm1, qword ptr [rdi + \i]
    vpcmpneqb k1, xmm0, xmm1
    vmovupd   zmm2, [rdx + \i * 8]
    vblendmpd zmm2{k1}, zmm2, [rsi + \i * 8]
    vmovupd   [rcx + \i * 8], zmm2
.endm

.text
.globl where_f64
.type where_f64, @function
.p2align 4
where_f64:
    cmp     r8, 64
    jb      .Lshort
    vpxor   xmm0, xmm0, xmm0
    lea     r10, [rdi + r8 - 64]        # the last block, in each buffer
    lea     r11, [rsi + r8 * 8 - 512]
    lea     rax, [rdx + r8 * 8 - 512]
    lea     r9, [rcx + r8 * 8 - 512]
    cmp     r8, ALIGN_MIN
    jb      .Lfew
    GROUP   0                           # first 8 elements, wherever out is
    cmp     r8, STREAM_MIN_N
    jae     .Lstream
    ALIGN
    lea     r8, [r10 - (PREFETCH_BYTES + 512) / 8]
    cmp     rdi, r8
    jae     .Lblock
.p2align 6
.Lfetchblock:
    prefetcht0 [rsi + PREFETCH_BYTES]
    prefetcht0 [rsi + PREFETCH_BYTES + 64]
    prefetcht0 [rsi + PREFETCH_BYTES + 128]
    prefetcht0 [rsi + PREFETCH_BYTES + 192]
    prefetcht0 [rsi + PREFETCH_BYTES + 256]
    prefetcht0 [rsi + PREFETCH_BYTES + 320]
    prefetcht0 [rsi + PREFETCH_BYTES + 384]
    prefetcht0 [rsi + PREFETCH_BYTES + 448]
    prefetcht0 [rdx + PREFETCH_BYTES]
    prefetcht0 [rdx + PREFETCH_BYTES + 64]
    prefetcht0 [rdx + PREFETCH_BYTES + 128]
    prefetcht0 [rdx + PREFETCH_BYTES + 192]
    prefetcht0 [rdx + PREFETCH_BYTES + 256]
    prefetcht0 [rdx + PREFETCH_BYTES + 320]
    prefetcht0 [rdx + PREFETCH_BYTES + 384]
    prefetcht0 [rdx + PREFETCH_BYTES + 448]
    BLOCK   rdi, rsi, rdx, rcx
    add     rdi, 64
    add     rsi, 512
    add     rdx, 512
    add     rcx, 512
    cmp     rdi, r8
    jb      .Lfetchblock
.p2align 6
.Lblock:
    BLOCK   rdi, rsi, rdx, rcx
    add     rdi, 64
    add     rsi, 512
    add     rdx, 512
    add     rcx, 512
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
    test    cl, 7
    jnz     .Lblock
.p2align 6
.Lstreamblock:
    BLOCK   rdi, rsi, rdx, rcx, vmovntpd
    add     rdi, 64
    add     rsi, 512
    add     rdx, 512
    add     rcx, 512
    cmp     rdi, r10
    jb      .Lstreamblock
    sfence
    jmp     .Llast

.Lshort:
    xor     eax, eax
    cmp     r8, 8
    jb      .Ltail
    vpxor   xmm0, xmm0, xmm0
    lea     r9, [r8 - 8]
    test    r9, r9
    jz      .Llastgroup
.Lgroup:
    GROUP   rax
    add     rax, 8
    cmp     rax, r9
    jb      .Lgroup
.Llastgroup:
    GROUP   r9
    vzeroupper
    ret

.Ltail:
    test    r8, r8
    jz      .Ldone
.Lone:
    mov     r9, [rdx + rax * 8]
    cmp     byte ptr [rdi + rax], 0
    cmovne  r9, [rsi + rax * 8]
    mov     [rcx + rax * 8], r9
    inc     rax
    cmp     rax, r8
    jb      .Lone
.Ldone:
    ret
.size where_f64, .-where_f64

.section .note.GNU-stack,"",@progbits
