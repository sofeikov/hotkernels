.intel_syntax noprefix
# double nanstd_all_f64(const double *a, size_t n, int64_t ddof);
#
# rdi = a, rsi = n >= 1, rdx = ddof. Returns in xmm0 bottleneck's
# nanstd(a, ddof=ddof) of the n elements, in memory order: two passes in
# order, the sum from +0.0 of the elements that are not NaN and their count;
# then, if the count exceeds ddof, the mean sum / count and the sum from +0.0
# of (v - mean) * (v - mean) over the same elements, the square rounded and
# then the sum, as bottleneck's x86-64 build for the baseline instruction set
# computes it; the result sqrt(sum / (count - ddof)), count - ddof formed in
# int64. NaN (bottleneck's NPY_NAN, the positive quiet NaN) when the count
# does not exceed ddof. Adding +0.0 for a NaN is the same as skipping it:
# each sum starts at +0.0, never becomes -0.0, and x + 0.0 is x.
#
# Each sum is one chain of `vaddsd` in bottleneck's order, which nothing can
# shorten. Everything else is off it: four elements are loaded at a time,
# their NaNs made +0.0 by `vcmpunordpd` and `vandnpd` (in the second pass
# after `vsubpd` of the mean, and squared by `vmulpd` after), the first
# pass's mask added to a count of NaN, and the four lanes moved down to be
# added one after another. The elements left after the fours one at a time.

.section .rodata
.p2align 3
.Lnan:
    .quad 0x7ff8000000000000

# Bytes of one element and of four.
.set ELEM, 8
.set QUAD, 32

# The four lanes of ymm1 added in order to the sum in xmm0. ymm4 to ymm6 are
# scratch.
.macro ADD4
    vpermilpd xmm4, xmm1, 1
    vextractf128 xmm5, ymm1, 1
    vpermilpd xmm6, xmm5, 1
    vaddsd  xmm0, xmm0, xmm1
    vaddsd  xmm0, xmm0, xmm4
    vaddsd  xmm0, xmm0, xmm5
    vaddsd  xmm0, xmm0, xmm6
.endm

.text
.globl nanstd_all_f64
.type nanstd_all_f64, @function
.p2align 4
nanstd_all_f64:
    vxorpd  xmm0, xmm0, xmm0            # the sum
    vpxor   xmm3, xmm3, xmm3            # minus the NaN, per lane
    lea     r8, [rdi + rsi * ELEM]      # the end
    mov     rcx, rsi
    and     rcx, -4
    lea     rcx, [rdi + rcx * ELEM]     # the end of the fours
    mov     r9, rdi                     # the start, for the second pass
    cmp     rdi, rcx
    jae     .Lone
.p2align 4
.Lfour:
    vmovupd ymm1, [rdi]
    vcmpunordpd ymm2, ymm1, ymm1
    vandnpd ymm1, ymm2, ymm1
    vpaddq  ymm3, ymm3, ymm2
    ADD4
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
    cmp     rdi, r8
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
    # rsi is the count.
    cmp     rsi, rdx
    jle     .Lnone
    vcvtsi2sd xmm1, xmm1, rsi
    vdivsd  xmm7, xmm0, xmm1            # the mean
    vbroadcastsd ymm7, xmm7
    vxorpd  xmm0, xmm0, xmm0
    mov     rdi, r9
    cmp     rdi, rcx
    jae     .Lone2
.p2align 4
.Lfour2:
    vmovupd ymm1, [rdi]
    vcmpunordpd ymm2, ymm1, ymm1
    vsubpd  ymm1, ymm1, ymm7
    vandnpd ymm1, ymm2, ymm1
    vmulpd  ymm1, ymm1, ymm1
    ADD4
    add     rdi, QUAD
    cmp     rdi, rcx
    jb      .Lfour2
.Lone2:
    cmp     rdi, r8
    jae     .Lstd
    vmovsd  xmm1, [rdi]
    vucomisd xmm1, xmm1
    jp      .Lnext2
    vsubsd  xmm1, xmm1, xmm7
    vmulsd  xmm1, xmm1, xmm1
    vaddsd  xmm0, xmm0, xmm1
.Lnext2:
    add     rdi, ELEM
    jmp     .Lone2
.Lstd:
    sub     rsi, rdx
    vcvtsi2sd xmm1, xmm1, rsi
    vdivsd  xmm0, xmm0, xmm1
    vsqrtsd xmm0, xmm0, xmm0
    vzeroupper
    ret
.Lnone:
    vmovsd  xmm0, [rip + .Lnan]
    vzeroupper
    ret

.size nanstd_all_f64, . - nanstd_all_f64
.section .note.GNU-stack,"",@progbits
