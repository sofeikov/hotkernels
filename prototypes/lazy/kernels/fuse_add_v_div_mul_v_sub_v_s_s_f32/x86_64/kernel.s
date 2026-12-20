.intel_syntax noprefix
# void fuse_add_v_div_mul_v_sub_v_s_s_f32(const float *a, const float *b, const float *c, float *out, size_t n, float s0, float s1);
# out[i] = a[i] + ((b[i] * (c[i] - s0)) / s1)
#
# a = rdi, b = rsi, c = rdx, out = rcx, n = r8, s0 = xmm0, s1 = xmm1.
#
# A fused kernel for the shape add(V0,div(mul(V1,sub(V2,S0)),S1)), written by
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
.globl fuse_add_v_div_mul_v_sub_v_s_s_f32
.type fuse_add_v_div_mul_v_sub_v_s_s_f32, @function
.p2align 4
fuse_add_v_div_mul_v_sub_v_s_s_f32:
    xor     eax, eax
    cmp     r8, 16
    jb      .Lsmall
    vbroadcastss ymm15, xmm0     # s0 in every lane
    vbroadcastss ymm14, xmm1     # s1 in every lane
    sub     r8, 16                # where the last block starts
.Lblock:
    vmovups     ymm0, ymmword ptr [rsi + rax*4]
    vmovups     ymm1, ymmword ptr [rsi + rax*4 + 32]
    vmovups     ymm2, ymmword ptr [rdx + rax*4]
    vmovups     ymm3, ymmword ptr [rdx + rax*4 + 32]
    vsubps      ymm2, ymm2, ymm15
    vsubps      ymm3, ymm3, ymm15
    vmulps      ymm0, ymm0, ymm2
    vmulps      ymm1, ymm1, ymm3
    vdivps      ymm0, ymm0, ymm14
    vdivps      ymm1, ymm1, ymm14
    vmovups     ymm2, ymmword ptr [rdi + rax*4]
    vmovups     ymm3, ymmword ptr [rdi + rax*4 + 32]
    vaddps      ymm2, ymm2, ymm0
    vaddps      ymm3, ymm3, ymm1
    vmovups     ymmword ptr [rcx + rax*4], ymm2
    vmovups     ymmword ptr [rcx + rax*4 + 32], ymm3
    add     rax, 16
    cmp     rax, r8
    jbe     .Lblock
    sub     rax, 16                 # where the block just done started
    cmp     rax, r8
    je      .Ldone
    mov     rax, r8                # 1 to 15 left: the block that ends with the arrays
    jmp     .Lblock
.Lsmall:
    test    r8, r8
    jz      .Ldone
.Lone:
    vmovss      xmm2, dword ptr [rsi + rax*4]
    vmovss      xmm3, dword ptr [rdx + rax*4]
    vsubss      xmm3, xmm3, xmm0
    vmulss      xmm2, xmm2, xmm3
    vdivss      xmm2, xmm2, xmm1
    vmovss      xmm3, dword ptr [rdi + rax*4]
    vaddss      xmm3, xmm3, xmm2
    vmovss      dword ptr [rcx + rax*4], xmm3
    inc     rax
    cmp     rax, r8
    jb      .Lone
.Ldone:
    vzeroupper
    ret
.size fuse_add_v_div_mul_v_sub_v_s_s_f32, .-fuse_add_v_div_mul_v_sub_v_s_s_f32

.section .note.GNU-stack,"",@progbits
