.intel_syntax noprefix
# double nanmean_f64(const double *x, size_t n);
#
# rdi = x, rsi = n >= 1. Returns np.nanmean(x) in xmm0, NumPy's bits: the
# sum of x with +0.0 in place of every NaN, made with the same additions in
# NumPy's pairwise order as np.sum makes on NumPy's NaN-free copy (spec.py),
# from +0.0, divided by the count of the elements that are not NaN:
#
#   pairwise(x, n), n < 8:     x[0] + x[1] + ... one after another from +0.0
#   pairwise(x, n), n <= 128:  a leaf. Eight running sums r0..r7, element i
#                              into r(i mod 8);
#                              ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7)),
#                              then the last n mod 8 elements one by one
#   pairwise(x, n), n > 128:   h = n / 2 rounded down to a multiple of 8;
#                              pairwise(x, h) + pairwise(x + h, n - h)
#   result:                    (0.0 + pairwise(x, n)) / count
#
# A NaN is replaced by a mask: `vcmpunordpd` of a vector with itself is all
# ones in a lane that holds a NaN and zero elsewhere, and `vandnpd` with it
# turns a NaN into +0.0 and leaves a number as it is. The same masks, all
# ones being -1 as an integer, are subtracted from two counters of 64-bit
# lanes, which so count the NaNs; the count of numbers is n less that.
# `vcmpunordpd` is a quiet comparison and raises nothing the binding has not
# left to NumPy. That is four vector instructions a vector of four elements
# (compare, and-not, count, add) on this core's three vector ports.
#
# A leaf's eight running sums are two ymm registers, lanes 0..3 holding
# r0..r3 and lanes 4..7 r4..r7, and start at +0.0 instead of at the leaf's
# first eight elements: +0.0 + v is v for every v but -0.0, and the sign of
# a zero never reaches the result (a zero added to a non-zero value gives
# that value exactly, and a zero sum becomes +0.0 at the final 0.0 + (...)).
# The combination is `vhaddpd` (r0 + r1, r4 + r5, r2 + r3, r6 + r7), the
# high half added to the low, and the two lanes added: exactly the
# reference's tree. Only the last leaf of the array has the n mod 8
# leftover elements, added one at a time after its sums are combined.
#
# The tree is walked with an explicit stack in a frame below rsp (no calls),
# as in sum_f64: a node longer than a leaf pushes its right half as
# (address, length) and goes on with its left half; when a node's sum is
# ready the top entry is popped: a pending right half is replaced by the sum
# just made (length 0 marks a sum) and walked; a sum is added to it, left +
# right, and the stack popped again. The stack holds at most one entry per
# level of the tree, fewer than STACK_ENTRIES (see sum_f64).
#
# From PREFETCH_MIN elements (8 MB, beyond the second-level cache) a leaf
# runs a copy of its loop that prefetches AHEAD bytes ahead: 1.15x to 1.20x
# from 4,194,304 elements. Below that the prefetch costs more than it
# brings, so the two loops are separate, each aligned to 32 bytes (unaligned,
# the added branch moved the loop and cost a fifth at small sizes).
# A prefetch past the end of the buffer reads nothing and cannot fault.
# The loop without the prefetch adds two blocks a step, after one block
# alone for an odd number: 1.17x where the array is in the second-level
# cache (65,536 to 262,144 elements).
#
# Every load is inside the buffer: a leaf's blocks end at its own end and
# the leftover elements are loaded one at a time.
#
# Registers: r8 address and r9 length (elements) of the current node, r10
# the top of the node stack (it grows up from rsp), rsi n throughout, ymm14
# and ymm15 the NaN counters. A node's sum comes back in xmm0.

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

.text

# Add the eax (>= 1) elements at rdx to xmm0 one after another, a NaN as
# +0.0, and count the NaNs in ymm15. `vmovsd` from memory clears the
# register's other lanes, so the mask's other lanes are zero and the 256-bit
# subtraction changes only lane 0. Uses rax, rdx, xmm2, xmm4.
.macro TAIL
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

# One leaf: r8 its address, r9 its length (8 to 128 elements). The sum
# comes back in xmm0. Uses rax, rcx, rdx, ymm0 to ymm5.
.macro LEAF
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
    vmovupd ymm2, [rcx]
    vmovupd ymm3, [rcx + 32]
    vcmpunordpd ymm4, ymm2, ymm2
    vcmpunordpd ymm5, ymm3, ymm3
    vandnpd ymm2, ymm4, ymm2
    vandnpd ymm3, ymm5, ymm3
    vpsubq  ymm14, ymm14, ymm4
    vpsubq  ymm15, ymm15, ymm5
    vaddpd  ymm0, ymm0, ymm2
    vaddpd  ymm1, ymm1, ymm3
    add     rcx, 64
    cmp     rcx, rdx
    jae     .Lleaf_combine\@
    .p2align 5
.Lleaf_loop\@:
    vmovupd ymm2, [rcx]
    vmovupd ymm3, [rcx + 32]
    vcmpunordpd ymm4, ymm2, ymm2
    vcmpunordpd ymm5, ymm3, ymm3
    vandnpd ymm2, ymm4, ymm2
    vandnpd ymm3, ymm5, ymm3
    vpsubq  ymm14, ymm14, ymm4
    vpsubq  ymm15, ymm15, ymm5
    vaddpd  ymm0, ymm0, ymm2
    vaddpd  ymm1, ymm1, ymm3
    vmovupd ymm6, [rcx + 64]
    vmovupd ymm7, [rcx + 96]
    vcmpunordpd ymm8, ymm6, ymm6
    vcmpunordpd ymm9, ymm7, ymm7
    vandnpd ymm6, ymm8, ymm6
    vandnpd ymm7, ymm9, ymm7
    vpsubq  ymm14, ymm14, ymm8
    vpsubq  ymm15, ymm15, ymm9
    vaddpd  ymm0, ymm0, ymm6
    vaddpd  ymm1, ymm1, ymm7
    add     rcx, 128
    cmp     rcx, rdx
    jb      .Lleaf_loop\@
    jmp     .Lleaf_combine\@
    .p2align 5
.Lleaf_pf\@:
    prefetcht0 [rcx + AHEAD]
    vmovupd ymm2, [rcx]
    vmovupd ymm3, [rcx + 32]
    vcmpunordpd ymm4, ymm2, ymm2
    vcmpunordpd ymm5, ymm3, ymm3
    vandnpd ymm2, ymm4, ymm2
    vandnpd ymm3, ymm5, ymm3
    vpsubq  ymm14, ymm14, ymm4
    vpsubq  ymm15, ymm15, ymm5
    vaddpd  ymm0, ymm0, ymm2
    vaddpd  ymm1, ymm1, ymm3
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
    TAIL
.Lleaf_done\@:
.endm

    .globl nanmean_f64
    .type nanmean_f64, @function
    .p2align 4
nanmean_f64:
    vpxor   xmm14, xmm14, xmm14
    vpxor   xmm15, xmm15, xmm15
    vxorpd  xmm0, xmm0, xmm0
    cmp     rsi, LANES
    jb      .Lshort
    sub     rsp, FRAME_BYTES
    mov     r10, rsp
    mov     r8, rdi
    mov     r9, rsi
.Ldescend:
    cmp     r9, LEAF_MAX
    jbe     .Lleaf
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
    jmp     .Ldescend

.Lleaf:
    LEAF

    # ---- A node's sum is in xmm0: combine it with the stack.
.Lascend:
    cmp     r10, rsp
    je      .Lwalk_done
    mov     r9, [r10 - 8]
    test    r9, r9
    jz      .Lcombine
    mov     r8, [r10 - 16]              # a pending right half: walk it,
    vmovsd  [r10 - 16], xmm0            # and keep the left half's sum in its place
    mov     qword ptr [r10 - 8], 0
    jmp     .Ldescend
.Lcombine:
    vaddsd  xmm0, xmm0, [r10 - 16]      # left + right
    sub     r10, 16
    jmp     .Lascend

.Lwalk_done:
    add     rsp, FRAME_BYTES
    jmp     .Lfinish

    # ---- Fewer than 8 elements: one after another from +0.0.
.Lshort:
    mov     rdx, rdi
    mov     eax, esi
    TAIL

.Lfinish:
    vxorpd  xmm1, xmm1, xmm1
    vaddsd  xmm0, xmm0, xmm1            # 0.0 + pairwise: a zero becomes +0.0
    vpaddq  ymm14, ymm14, ymm15
    vextracti128 xmm1, ymm14, 1
    vpaddq  xmm1, xmm1, xmm14
    vpshufd xmm2, xmm1, 0x4e
    vpaddq  xmm1, xmm1, xmm2
    vmovq   rax, xmm1                   # the NaNs
    sub     rsi, rax                    # the numbers
    vxorpd  xmm1, xmm1, xmm1
    vcvtsi2sd xmm1, xmm1, rsi
    vdivsd  xmm0, xmm0, xmm1
    vzeroupper
    ret
.size nanmean_f64, .-nanmean_f64

.section .note.GNU-stack,"",@progbits
