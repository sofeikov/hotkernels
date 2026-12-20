.intel_syntax noprefix
# void fuse_max_s_min_s_v_f32(const float *a, float *out, size_t n, float s0, float s1);
# out[i] = larger(s0, smaller(s1, a[i]))
#
# a = rdi, out = rsi, n = rdx, s0 = xmm0, s1 = xmm1.
#
# A fused kernel for the shape max(S0,min(S1,V0)), written by
# prototypes/lazy/make_kernel.py from that name. Every operation is one AVX
# instruction that rounds once, in the order NumPy's passes make them: no
# multiply-add, and a division is a division. np.maximum and
# np.minimum are vmaxps and vminps with a NaN of the first operand carried
# through, which is NumPy's rule on x86-64: of two zeros, the second operand.
#
# 16 elements per iteration, two ymm registers, every address
# the array's base plus the index in rax. Every load of an iteration comes
# before its store, so out may be one of the arrays itself for a length that
# is a multiple of 16 or below 16. A remainder of 1 to 15 elements is
# one more block that ends exactly at the end of the arrays and overlaps the
# block before it, computed from the arrays again: there out must not overlap
# an array. Fewer than 16 elements are done one at a time.

.text
.globl fuse_max_s_min_s_v_f32
.type fuse_max_s_min_s_v_f32, @function
.p2align 4
fuse_max_s_min_s_v_f32:
    xor     eax, eax
    cmp     rdx, 16
    jb      .Lsmall
    vbroadcastss ymm15, xmm0     # s0 in every lane
    vbroadcastss ymm14, xmm1     # s1 in every lane
    sub     rdx, 16                # where the last block starts
.Lblock:
    vmovups     ymm0, ymmword ptr [rdi + rax*4]
    vmovups     ymm1, ymmword ptr [rdi + rax*4 + 32]
    vcmpunordps ymm13, ymm14, ymm14
    vblendvps   ymm13, ymm0, ymm14, ymm13
    vminps      ymm0, ymm14, ymm13
    vcmpunordps ymm13, ymm14, ymm14
    vblendvps   ymm13, ymm1, ymm14, ymm13
    vminps      ymm1, ymm14, ymm13
    vcmpunordps ymm13, ymm15, ymm15
    vblendvps   ymm13, ymm0, ymm15, ymm13
    vmaxps      ymm0, ymm15, ymm13
    vcmpunordps ymm13, ymm15, ymm15
    vblendvps   ymm13, ymm1, ymm15, ymm13
    vmaxps      ymm1, ymm15, ymm13
    vmovups     ymmword ptr [rsi + rax*4], ymm0
    vmovups     ymmword ptr [rsi + rax*4 + 32], ymm1
    add     rax, 16
    cmp     rax, rdx
    jbe     .Lblock
    sub     rax, 16                 # where the block just done started
    cmp     rax, rdx
    je      .Ldone
    mov     rax, rdx                # 1 to 15 left: the block that ends with the arrays
    jmp     .Lblock
.Lsmall:
    test    rdx, rdx
    jz      .Ldone
.Lone:
    vmovss      xmm2, dword ptr [rdi + rax*4]
    vcmpunordss xmm13, xmm1, xmm1
    vblendvps   xmm13, xmm2, xmm1, xmm13
    vminss      xmm2, xmm1, xmm13
    vcmpunordss xmm13, xmm0, xmm0
    vblendvps   xmm13, xmm2, xmm0, xmm13
    vmaxss      xmm2, xmm0, xmm13
    vmovss      dword ptr [rsi + rax*4], xmm2
    inc     rax
    cmp     rax, rdx
    jb      .Lone
.Ldone:
    vzeroupper
    ret
.size fuse_max_s_min_s_v_f32, .-fuse_max_s_min_s_v_f32

.section .note.GNU-stack,"",@progbits
