# BROKEN ON PURPOSE: copies each element through a floating-point add of -0.0
# size_t compress_f32(const float *x, const bool *mask, float *out, size_t n);
# x + (-0.0) is x for every number, both zeros and every quiet NaN, sign and
# payload included, so this is right on every value class but one: it sets
# the quiet bit of a signalling NaN. Caught only by `nan_signalling_*`.
    .intel_syntax noprefix
    .text
    .globl  compress_f32
    .type   compress_f32, @function
    .p2align 4
compress_f32:
    xor     r8d, r8d                        # i
    xor     eax, eax                        # number written
    mov     r11d, 0x80000000
    vmovd   xmm1, r11d                      # -0.0
.Lloop:
    cmp     r8, rcx
    jae     .Ldone
    movzx   r9d, byte ptr [rsi + r8]
    test    r9d, r9d
    jz      .Lnext
    vmovss  xmm0, dword ptr [rdi + r8*4]
    vaddss  xmm0, xmm0, xmm1                # BUG: quiets a signalling NaN
    vmovss  dword ptr [rdx + rax*4], xmm0
    inc     rax
.Lnext:
    inc     r8
    jmp     .Lloop
.Ldone:
    ret

    .section .note.GNU-stack,"",@progbits
