.intel_syntax noprefix
# void fuse_mul_s_add_s_v_f32(const float *a, float *out, size_t n, float s0, float s1);
# out[i] = s0 * (s1 + a[i])
#
# a = rdi, out = rsi, n = rdx, s0 = xmm0, s1 = xmm1.
#
# A fused kernel for the shape mul(S0,add(S1,V0)), written by
# prototypes/lazy/make_kernel.py from that name. Every operation is one AVX
# instruction that rounds once, in the order NumPy's passes make them: no
# multiply-add, and a division is a division.
#
# 16 elements per iteration, two ymm registers, every address
# the array's base plus the index in rax. Every load of an iteration comes
# before its store, so out may be one of the arrays itself for a length that
# is a multiple of 16 or below 16. A remainder of 1 to 15 elements is
# one more block that ends exactly at the end of the arrays and overlaps the
# block before it, computed from the arrays again: there out must not overlap
# an array. Fewer than 16 elements are done one at a time.

.text
.globl fuse_mul_s_add_s_v_f32
.type fuse_mul_s_add_s_v_f32, @function
.p2align 4
fuse_mul_s_add_s_v_f32:
    xor     eax, eax
    cmp     rdx, 16
    jb      .Lsmall
    vbroadcastss ymm15, xmm0     # s0 in every lane
    vbroadcastss ymm14, xmm1     # s1 in every lane
    sub     rdx, 16                # where the last block starts
.Lblock:
    vmovups     ymm0, ymmword ptr [rdi + rax*4]
    vmovups     ymm1, ymmword ptr [rdi + rax*4 + 32]
    vaddps      ymm0, ymm14, ymm0
    vaddps      ymm1, ymm14, ymm1
    vmulps      ymm0, ymm15, ymm0
    vmulps      ymm1, ymm15, ymm1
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
    vaddss      xmm2, xmm1, xmm2
    vmulss      xmm2, xmm0, xmm2
    vmovss      dword ptr [rsi + rax*4], xmm2
    inc     rax
    cmp     rax, rdx
    jb      .Lone
.Ldone:
    vzeroupper
    ret
.size fuse_mul_s_add_s_v_f32, .-fuse_mul_s_add_s_v_f32

.section .note.GNU-stack,"",@progbits
