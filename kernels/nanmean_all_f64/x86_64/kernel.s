.intel_syntax noprefix
# double nanmean_all_f64(const double *a, size_t n);
#
# rdi = a, rsi = n >= 1. Returns in xmm0 bottleneck's nanmean of the n
# elements, in memory order: their sum in order from +0.0, NaN skipped,
# divided by the count of the others; NaN (bottleneck's NPY_NAN, the positive
# quiet NaN) when there is none. Adding +0.0 for a NaN is the same as
# skipping it: the sum starts at +0.0, never becomes -0.0, and x + 0.0 is x.
#
# The sum is one chain of `vaddsd` in bottleneck's order, which nothing can
# shorten. Everything else is off it: four elements are loaded at a time,
# their NaNs made +0.0 by `vcmpunordpd` and `vandnpd`, the mask added to a
# count of NaN, and the four lanes moved down to be added one after another.
# The elements left after the fours one at a time.

.section .rodata
.p2align 3
.Lnan:
    .quad 0x7ff8000000000000

# Bytes of one element and of four.
.set ELEM, 8
.set QUAD, 32

.text
.globl nanmean_all_f64
.type nanmean_all_f64, @function
.p2align 4
nanmean_all_f64:
    vxorpd  xmm0, xmm0, xmm0            # the sum
    vpxor   xmm3, xmm3, xmm3            # minus the NaN, per lane
    lea     rdx, [rdi + rsi * ELEM]     # the end
    mov     rcx, rsi
    and     rcx, -4
    lea     rcx, [rdi + rcx * ELEM]     # the end of the fours
    cmp     rdi, rcx
    jae     .Lone
.p2align 4
.Lfour:
    vmovupd ymm1, [rdi]
    vcmpunordpd ymm2, ymm1, ymm1
    vandnpd ymm1, ymm2, ymm1
    vpaddq  ymm3, ymm3, ymm2
    vpermilpd xmm4, xmm1, 1
    vextractf128 xmm5, ymm1, 1
    vpermilpd xmm6, xmm5, 1
    vaddsd  xmm0, xmm0, xmm1
    vaddsd  xmm0, xmm0, xmm4
    vaddsd  xmm0, xmm0, xmm5
    vaddsd  xmm0, xmm0, xmm6
    add     rdi, QUAD
    cmp     rdi, rcx
    jb      .Lfour
    vextracti128 xmm4, ymm3, 1
    vpaddq  xmm3, xmm3, xmm4
    vpshufd xmm4, xmm3, 0xee
    vpaddq  xmm3, xmm3, xmm4
    vmovq   rax, xmm3
    add     rsi, rax                    # the count so far
.Lone:
    cmp     rdi, rdx
    jae     .Lmean
    vmovsd  xmm1, [rdi]
    vucomisd xmm1, xmm1
    jnp     .Lnumber
    dec     rsi
    jmp     .Lnext
.Lnumber:
    vaddsd  xmm0, xmm0, xmm1
.Lnext:
    add     rdi, ELEM
    jmp     .Lone
.Lmean:
    test    rsi, rsi
    jz      .Lnone
    vcvtsi2sd xmm1, xmm1, rsi
    vdivsd  xmm0, xmm0, xmm1
    vzeroupper
    ret
.Lnone:
    vmovsd  xmm0, [rip + .Lnan]
    vzeroupper
    ret

.size nanmean_all_f64, . - nanmean_all_f64
.section .note.GNU-stack,"",@progbits
