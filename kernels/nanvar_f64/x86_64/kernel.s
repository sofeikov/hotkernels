.intel_syntax noprefix
# double nanvar_f64(const double *x, size_t n, int64_t ddof);
#
# rdi = x, rsi = n >= 1, rdx = ddof. Returns np.nanvar(x, ddof=ddof) in
# xmm0, NumPy's bits (spec.py): with z the array with +0.0 in place of every
# NaN and count the number of elements that are not NaN,
#
#   mean    = (0.0 + pairwise(z)) / count
#   squares = 0.0 + pairwise(s), s[i] = (z[i] - mean) * (z[i] - mean), or
#             +0.0 where x[i] is NaN; the product and the sum are two
#             roundings, never fused
#   result  = squares / (count - ddof) if count - ddof > 0, else +NaN
#
# in NumPy's pairwise order, the same tree for both sums:
#
#   pairwise(x, n), n < 8:     x[0] + x[1] + ... one after another from +0.0
#   pairwise(x, n), n <= 128:  a leaf. Eight running sums r0..r7, element i
#                              into r(i mod 8);
#                              ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7)),
#                              then the last n mod 8 elements one by one
#   pairwise(x, n), n > 128:   h = n / 2 rounded down to a multiple of 8;
#                              pairwise(x, h) + pairwise(x + h, n - h)
#
# The tree is walked twice, as in nanmean_f64 (see its header for the walk,
# the leaf and why its running sums may start at +0.0): first for the sum
# and the count, a NaN masked to +0.0 by `vcmpunordpd` and `vandnpd` and
# the masks subtracted from two counters of NaNs; then for the squares.
#
# The second walk, with a finite mean, takes the mask from the square
# rather than from x, so that the load folds into the subtraction: `mean -
# x` is NaN exactly where x is (an infinite x gives an infinity), and so is
# its square. `vsubpd` with the load folded in, `vmulpd`, `vcmpunordpd` and
# `vandnpd` of the square, `vaddpd`: five vector instructions a vector of
# four. `mean - x` rather than `x - mean`: the two are each other's negation
# exactly (rounding to nearest is symmetric, and x == mean gives +0.0 both
# ways), so their squares are equal. `vmaxpd` with +0.0 would turn the NaNs
# into +0.0 in one instruction, as `fmaxnm` does on ARM64, but it raises the
# invalid-operation flag for a quiet NaN, and the binding hands a call that
# raised a flag NumPy does not raise back to NumPy. A mean that is not
# finite (an infinity in x, or no numbers at all) takes the masked second
# walk: `x - mean`, the square, and the mask of x's NaNs. The test for a
# finite mean is on its bits, so it raises nothing either. An array without
# NaNs (the first walk counted none) with a finite mean needs no mask at
# all: `vsubpd`, `vmulpd`, `vaddpd`, three instructions a vector.
#
# From PREFETCH_MIN elements (8 MB, beyond the second-level cache) a leaf
# runs a copy of its loop that prefetches AHEAD bytes ahead. A prefetch
# past the end of the buffer reads nothing and cannot fault. Each leaf loop
# is aligned to 32 bytes. The loop without the prefetch adds two blocks a
# step, after one block alone for an odd number.
#
# Every load is inside the buffer: a leaf's blocks end at its own end and
# the leftover elements are loaded one at a time.
#
# Registers: rdi x and rsi n throughout, r8 address and r9 length
# (elements) of the current node, r10 the top of the node stack (it grows
# up from rsp), r11 ddof and then count - ddof, ymm14 and ymm15 the NaN
# counters of the first walk, ymm9 the mean in every lane in the second. A node's sum comes back in xmm0.

# Entries in the node stack: one per level of the tree, see sum_f64.
.set STACK_ENTRIES, 64
# Bytes of the frame: 16 per entry, a multiple of 16 so rsp keeps its alignment.
.set FRAME_BYTES, STACK_ENTRIES * 16
# The largest node summed as one leaf, in elements (NumPy's PW_BLOCKSIZE).
.set LEAF_MAX, 128
# Elements of a block: the eight running sums of a leaf.
.set LANES, 8
# From this many elements (8 MB, beyond the second-level cache) a leaf
# prefetches AHEAD bytes ahead of its loads.
.set PREFETCH_MIN, 1048576
.set AHEAD, 2048
# The bits of +infinity shifted left by one: a double whose bits without the
# sign, shifted so, are below this is finite.
.set INF_BITS_SHIFTED, 0xffe0000000000000

.section .rodata
.p2align 3
# NumPy's result when count - ddof is not above zero: np.nan, the positive
# quiet NaN.
.Lnan:
    .quad 0x7ff8000000000000

.text

# ---- The terms. A block adds the eight elements at \p to the running sums
# \a and \b; a tail adds the eax (>= 1) elements at rdx to xmm0 one after
# another. Both use ymm2 to ymm5.

# First walk: x, a NaN as +0.0, the NaNs counted.
.macro BLOCK_SUM a, b, p
    vmovupd ymm2, [\p]
    vmovupd ymm3, [\p + 32]
    vcmpunordpd ymm4, ymm2, ymm2
    vcmpunordpd ymm5, ymm3, ymm3
    vandnpd ymm2, ymm4, ymm2
    vandnpd ymm3, ymm5, ymm3
    vpsubq  ymm14, ymm14, ymm4
    vpsubq  ymm15, ymm15, ymm5
    vaddpd  \a, \a, ymm2
    vaddpd  \b, \b, ymm3
.endm

# `vmovsd` from memory clears the register's other lanes, so the mask's
# other lanes are zero and the 256-bit subtraction changes only lane 0.
.macro TAIL_SUM
.Ltail\@:
    vmovsd  xmm2, [rdx]
    vcmpunordsd xmm4, xmm2, xmm2
    vandnpd xmm2, xmm4, xmm2
    vpsubq  ymm15, ymm15, ymm4
    vaddsd  xmm0, xmm0, xmm2
    add     rdx, 8
    dec     eax
    jnz     .Ltail\@
.endm

# Second walk, finite mean and no NaN in x: (mean - x)^2.
.macro BLOCK_SQ_PLAIN a, b, p
    vsubpd  ymm2, ymm9, [\p]
    vsubpd  ymm3, ymm9, [\p + 32]
    vmulpd  ymm2, ymm2, ymm2
    vmulpd  ymm3, ymm3, ymm3
    vaddpd  \a, \a, ymm2
    vaddpd  \b, \b, ymm3
.endm

.macro TAIL_SQ_PLAIN
.Ltail\@:
    vsubsd  xmm2, xmm9, [rdx]
    vmulsd  xmm2, xmm2, xmm2
    vaddsd  xmm0, xmm0, xmm2
    add     rdx, 8
    dec     eax
    jnz     .Ltail\@
.endm

# Second walk, finite mean: (mean - x)^2, +0.0 where that is NaN.
.macro BLOCK_SQ a, b, p
    vsubpd  ymm2, ymm9, [\p]
    vsubpd  ymm3, ymm9, [\p + 32]
    vmulpd  ymm2, ymm2, ymm2
    vmulpd  ymm3, ymm3, ymm3
    vcmpunordpd ymm4, ymm2, ymm2
    vcmpunordpd ymm5, ymm3, ymm3
    vandnpd ymm2, ymm4, ymm2
    vandnpd ymm3, ymm5, ymm3
    vaddpd  \a, \a, ymm2
    vaddpd  \b, \b, ymm3
.endm

.macro TAIL_SQ
.Ltail\@:
    vsubsd  xmm2, xmm9, [rdx]
    vmulsd  xmm2, xmm2, xmm2
    vcmpunordsd xmm4, xmm2, xmm2
    vandnpd xmm2, xmm4, xmm2
    vaddsd  xmm0, xmm0, xmm2
    add     rdx, 8
    dec     eax
    jnz     .Ltail\@
.endm

# Second walk, a mean that is not finite: (x - mean)^2, +0.0 where x is NaN.
.macro BLOCK_SQ_MASKED a, b, p
    vmovupd ymm2, [\p]
    vmovupd ymm3, [\p + 32]
    vcmpunordpd ymm4, ymm2, ymm2
    vcmpunordpd ymm5, ymm3, ymm3
    vsubpd  ymm2, ymm2, ymm9
    vsubpd  ymm3, ymm3, ymm9
    vmulpd  ymm2, ymm2, ymm2
    vmulpd  ymm3, ymm3, ymm3
    vandnpd ymm2, ymm4, ymm2
    vandnpd ymm3, ymm5, ymm3
    vaddpd  \a, \a, ymm2
    vaddpd  \b, \b, ymm3
.endm

.macro TAIL_SQ_MASKED
.Ltail\@:
    vmovsd  xmm2, [rdx]
    vcmpunordsd xmm4, xmm2, xmm2
    vsubsd  xmm2, xmm2, xmm9
    vmulsd  xmm2, xmm2, xmm2
    vandnpd xmm2, xmm4, xmm2
    vaddsd  xmm0, xmm0, xmm2
    add     rdx, 8
    dec     eax
    jnz     .Ltail\@
.endm

# One leaf of terms \block and \tail: r8 its address, r9 its length (8 to
# 128 elements). The sum comes back in xmm0. Uses rax, rcx, rdx, ymm0 to
# ymm5.
.macro LEAF block, tail
    vxorpd  xmm0, xmm0, xmm0
    vxorpd  xmm1, xmm1, xmm1
    mov     rax, r9
    and     rax, -LANES
    lea     rdx, [r8 + rax*8]           # end of the whole blocks
    mov     rcx, r8
    cmp     rsi, PREFETCH_MIN
    jae     .Lleaf_pf\@
    test    eax, LANES                  # an odd number of blocks: one first
    jz      .Lleaf_loop\@
    \block  ymm0, ymm1, rcx
    add     rcx, 64
    cmp     rcx, rdx
    jae     .Lleaf_combine\@
    .p2align 5
.Lleaf_loop\@:
    \block  ymm0, ymm1, rcx
    \block  ymm0, ymm1, rcx+64
    add     rcx, 128
    cmp     rcx, rdx
    jb      .Lleaf_loop\@
    jmp     .Lleaf_combine\@
    .p2align 5
.Lleaf_pf\@:
    prefetcht0 [rcx + AHEAD]
    \block  ymm0, ymm1, rcx
    add     rcx, 64
    cmp     rcx, rdx
    jb      .Lleaf_pf\@
.Lleaf_combine\@:
    vhaddpd ymm0, ymm0, ymm1            # r0+r1, r4+r5, r2+r3, r6+r7
    vextractf128 xmm1, ymm0, 1
    vaddpd  xmm0, xmm0, xmm1            # (r0+r1)+(r2+r3), (r4+r5)+(r6+r7)
    vunpckhpd xmm1, xmm0, xmm0
    vaddsd  xmm0, xmm0, xmm1
    mov     eax, r9d
    and     eax, LANES - 1
    jz      .Lleaf_done\@
    \tail
.Lleaf_done\@:
.endm

# The whole tree of x (n >= 8 elements) in terms \block and \tail, walked
# with the node stack in the frame at rsp. The sum comes back in xmm0. A
# node longer than a leaf pushes its right half as (address, length) and
# goes on with its left half; when a node's sum is ready the top entry is
# popped: a pending right half is replaced by the sum just made (length 0
# marks a sum) and walked; a sum is added to it, left + right, and the
# stack popped again.
.macro WALK block, tail
    mov     r10, rsp
    mov     r8, rdi
    mov     r9, rsi
.Ldescend\@:
    cmp     r9, LEAF_MAX
    jbe     .Lleaf\@
    mov     rax, r9
    shr     rax, 4
    shl     rax, 3                      # left half h
    mov     rcx, r9
    sub     rcx, rax                    # right half
    lea     rdx, [r8 + rax*8]
    mov     [r10], rdx                  # push the right half
    mov     [r10 + 8], rcx
    add     r10, 16
    mov     r9, rax
    jmp     .Ldescend\@
.Lleaf\@:
    LEAF    \block, \tail
.Lascend\@:
    cmp     r10, rsp
    je      .Lwalk_done\@
    mov     r9, [r10 - 8]
    test    r9, r9
    jz      .Lcombine\@
    mov     r8, [r10 - 16]              # a pending right half: walk it,
    vmovsd  [r10 - 16], xmm0            # and keep the left half's sum in its place
    mov     qword ptr [r10 - 8], 0
    jmp     .Ldescend\@
.Lcombine\@:
    vaddsd  xmm0, xmm0, [r10 - 16]      # left + right
    sub     r10, 16
    jmp     .Lascend\@
.Lwalk_done\@:
.endm

# The mean from the sum in xmm0 and the NaN counters: the mean in every
# lane of ymm9, count - ddof in r11. Uses rax, ymm0 to ymm2.
.macro MEAN
    vxorpd  xmm1, xmm1, xmm1
    vaddsd  xmm0, xmm0, xmm1            # 0.0 + pairwise: a zero becomes +0.0
    vpaddq  ymm14, ymm14, ymm15
    vextracti128 xmm1, ymm14, 1
    vpaddq  xmm1, xmm1, xmm14
    vpshufd xmm2, xmm1, 0x4e
    vpaddq  xmm1, xmm1, xmm2
    vmovq   rax, xmm1                   # the NaNs
    neg     rax
    add     rax, rsi                    # the count of numbers
    sub     r11, rax
    neg     r11                         # count - ddof, in int64 as NumPy forms it
    vxorpd  xmm1, xmm1, xmm1
    vcvtsi2sd xmm1, xmm1, rax
    vdivsd  xmm0, xmm0, xmm1
    vbroadcastsd ymm9, xmm0
.endm

    .globl nanvar_f64
    .type nanvar_f64, @function
    .p2align 4
nanvar_f64:
    mov     r11, rdx
    vpxor   xmm14, xmm14, xmm14
    vpxor   xmm15, xmm15, xmm15
    cmp     rsi, LANES
    jb      .Lshort
    sub     rsp, FRAME_BYTES
    WALK    BLOCK_SUM, TAIL_SUM
    MEAN
    mov     rdx, rax                    # the count of numbers
    vmovq   rax, xmm0
    add     rax, rax                    # the mean's bits without the sign
    mov     rcx, INF_BITS_SHIFTED
    cmp     rax, rcx
    jae     .Lnot_finite                # an infinity or a NaN
    cmp     rdx, rsi
    jne     .Lsome_nan
    WALK    BLOCK_SQ_PLAIN, TAIL_SQ_PLAIN
    add     rsp, FRAME_BYTES
    jmp     .Lfinish
.Lsome_nan:
    WALK    BLOCK_SQ, TAIL_SQ
    add     rsp, FRAME_BYTES
    jmp     .Lfinish
.Lnot_finite:
    WALK    BLOCK_SQ_MASKED, TAIL_SQ_MASKED
    add     rsp, FRAME_BYTES
    jmp     .Lfinish

    # ---- Fewer than 8 elements: one after another from +0.0, both sums.
.Lshort:
    vxorpd  xmm0, xmm0, xmm0
    mov     rdx, rdi
    mov     eax, esi
    TAIL_SUM
    MEAN
    vxorpd  xmm0, xmm0, xmm0
    mov     rdx, rdi
    mov     eax, esi
    TAIL_SQ_MASKED

.Lfinish:
    vxorpd  xmm1, xmm1, xmm1
    vaddsd  xmm0, xmm0, xmm1            # 0.0 + pairwise: a zero becomes +0.0
    test    r11, r11
    jle     .Lno_dof
    vcvtsi2sd xmm1, xmm1, r11
    vdivsd  xmm0, xmm0, xmm1
    vzeroupper
    ret
.Lno_dof:
    vmovsd  xmm0, [rip + .Lnan]
    vzeroupper
    ret
.size nanvar_f64, .-nanvar_f64

.section .note.GNU-stack,"",@progbits
