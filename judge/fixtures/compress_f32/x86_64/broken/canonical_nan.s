# BROKEN ON PURPOSE: writes every NaN as the default quiet NaN
# size_t compress_f32(const float *x, const bool *mask, float *out, size_t n);
# The default NaN is the bits of np.nan, the only NaN the general value
# classes make, so this is right on all of them. Caught only by
# `nan_payload_*`, `nan_negative_*` and `nan_signalling_*`.
    .intel_syntax noprefix
    .text
    .globl  compress_f32
    .type   compress_f32, @function
    .p2align 4
compress_f32:
    xor     r8d, r8d                        # i
    xor     eax, eax                        # number written
.Lloop:
    cmp     r8, rcx
    jae     .Ldone
    movzx   r9d, byte ptr [rsi + r8]
    test    r9d, r9d
    jz      .Lnext
    mov     r10d, dword ptr [rdi + r8*4]
    vmovd   xmm0, r10d
    vucomiss xmm0, xmm0
    jnp     .Lstore                         # ordered: not a NaN
    mov     r10d, 0x7fc00000                # BUG: sign, payload and quiet bit lost
.Lstore:
    mov     dword ptr [rdx + rax*4], r10d
    inc     rax
.Lnext:
    inc     r8
    jmp     .Lloop
.Ldone:
    ret

    .section .note.GNU-stack,"",@progbits
