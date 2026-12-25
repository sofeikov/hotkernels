.intel_syntax noprefix
# void maskfill_f64(double *x, const bool *mask, size_t n, double value);
#
# rdi = x, rsi = mask, rdx = n, xmm0 = value. Writes value to x[i] wherever
# mask[i] is not zero. x is read and modified in place.
#
# AVX-512 (x86-64-v4) version. Elements are written with masked stores
# `vmovupd [dst]{k}, zmm0`, so unselected elements are never written and
# `value`'s bits (NaN payload, signed zero, denormal) arrive unchanged. Any
# non-zero mask byte is treated as true via `vpcmpneqb`.
#
# `x` is first brought to a 64-byte cache-line boundary by issuing one masked
# store of the first eight elements and advancing by 0..7 elements. Each block
# of 64 elements uses one `vpcmpneqb` into a 64-bit opmask:
#   - zero mask: skipped completely (no stores)
#   - 1..SPARSE_MAX set bits: scalar `tzcnt`/`blsr` stores, never touching
#     unselected cache lines and using no stack memory
#   - dense: eight masked `vmovupd [dst]{k}, zmm0` stores, with prefetches
#     for long arrays
#
# Paths, by what is left:
#   first       one masked store of the first 8 elements, then align x to 64B
#   64 or more  blocks of 64: skip, sparse scalar, or eight masked zmm stores
#   after them  one masked store per 8, then one overlapping store of the last 8
#   n of 1..7   one element at a time

# A block of 64 with more selected elements than this uses masked zmm stores.
.set SPARSE_MAX, 4

# How far ahead of a dense block its lines are prefetched, in bytes.
.set PREFETCH_AHEAD, 1024

# Dense blocks prefetch while at least this many blocks remain.
.set PREFETCH_BLOCKS, 128

.text
.globl maskfill_f64
.type maskfill_f64, @function
.p2align 4
maskfill_f64:
    cmp     rdx, 8
    jb      .Ltail
    vbroadcastsd zmm0, xmm0
    vpxor   xmm1, xmm1, xmm1
    # First 8 elements, then advance x to a 64-byte boundary so dense masked
    # stores each stay within a single cache line.
    vmovq       xmm2, qword ptr [rsi]
    vpcmpneqb   k1, xmm1, xmm2
    vmovupd     [rdi]{k1}, zmm0
    mov     eax, edi
    neg     eax
    and     eax, 63
    shr     eax, 3                      # elements to 64-byte boundary, 0..7
    add     rsi, rax
    lea     rdi, [rdi + rax * 8]
    sub     rdx, rax
    mov     rcx, rdx
    shr     rcx, 6                      # blocks of 64
    jz      .Lgroups
    vmovq   r9, xmm0                    # raw bits of value for sparse stores
.p2align 6
.Lblock:
    vpcmpneqb k1, zmm1, zmmword ptr [rsi]
    kmovq   rax, k1
    test    rax, rax
    jz      .Lnext_block
    popcnt  r8, rax
    cmp     r8, SPARSE_MAX
    ja      .Ldense
    # Sparse block (1..SPARSE_MAX set bits). First slot always has CF=0, so
    # r10 is a valid element address; any later empty slot rewrites r10.
    tzcnt   r8, rax
    lea     r10, [rdi + r8 * 8]
    mov     [r10], r9
    blsr    rax, rax
    tzcnt   r8, rax
    lea     r11, [rdi + r8 * 8]
    cmovnc  r10, r11
    mov     [r10], r9
    blsr    rax, rax
    tzcnt   r8, rax
    lea     r11, [rdi + r8 * 8]
    cmovnc  r10, r11
    mov     [r10], r9
    blsr    rax, rax
    tzcnt   r8, rax
    lea     r11, [rdi + r8 * 8]
    cmovnc  r10, r11
    mov     [r10], r9
.Lnext_block:
    add     rsi, 64
    add     rdi, 512
    dec     rcx
    jnz     .Lblock
    jmp     .Lgroups

.p2align 4
.Ldense:
    cmp     rcx, PREFETCH_BLOCKS
    jb      .Lnear
    prefetcht0 [rdi + PREFETCH_AHEAD]
    prefetcht0 [rdi + PREFETCH_AHEAD + 64]
    prefetcht0 [rdi + PREFETCH_AHEAD + 128]
    prefetcht0 [rdi + PREFETCH_AHEAD + 192]
    prefetcht0 [rdi + PREFETCH_AHEAD + 256]
    prefetcht0 [rdi + PREFETCH_AHEAD + 320]
    prefetcht0 [rdi + PREFETCH_AHEAD + 384]
    prefetcht0 [rdi + PREFETCH_AHEAD + 448]
.Lnear:
    kshiftrq k2, k1, 8
    kshiftrq k3, k1, 16
    kshiftrq k4, k1, 24
    kshiftrq k5, k1, 32
    kshiftrq k6, k1, 40
    kshiftrq k7, k1, 48

    vmovupd [rdi]{k1}, zmm0
    vmovupd [rdi + 64]{k2}, zmm0
    vmovupd [rdi + 128]{k3}, zmm0
    vmovupd [rdi + 192]{k4}, zmm0
    vmovupd [rdi + 256]{k5}, zmm0
    vmovupd [rdi + 320]{k6}, zmm0
    vmovupd [rdi + 384]{k7}, zmm0
    kshiftrq k1, k1, 56
    vmovupd [rdi + 448]{k1}, zmm0

    add     rsi, 64
    add     rdi, 512
    dec     rcx
    jnz     .Lblock

.Lgroups:
    and     edx, 63
    jz      .Lend
    # n >= 8 here, so the last 8 elements are always inside the buffers.
    lea     r8, [rsi + rdx - 8]
    lea     r9, [rdi + rdx * 8 - 64]
    cmp     edx, 8
    jb      .Llast
.Lgroup:
    vmovq       xmm2, qword ptr [rsi]
    vpcmpneqb   k1, xmm1, xmm2
    vmovupd     [rdi]{k1}, zmm0
    add     rsi, 8
    add     rdi, 64
    sub     edx, 8
    cmp     edx, 8
    jae     .Lgroup
.Llast:
    vmovq       xmm2, qword ptr [r8]
    vpcmpneqb   k1, xmm1, xmm2
    vmovupd     [r9]{k1}, zmm0
.Lend:
    vzeroupper
    ret

.Ltail:
    vmovq   rax, xmm0
    test    edx, edx
    jz      .Ldone
.Lone:
    cmp     byte ptr [rsi], 0
    je      .Lskip
    mov     [rdi], rax
.Lskip:
    add     rdi, 8
    inc     rsi
    dec     edx
    jnz     .Lone
.Ldone:
    ret
.size maskfill_f64, .-maskfill_f64

.section .note.GNU-stack,"",@progbits
