# int64_t argmax_f32(const float *x, size_t n);   n >= 1
# Simple AVX-512 fixture used to test the judge. Deliberately not tuned.
# Uses a non-zero zmm register (dirtying AVX and ZMM_Hi256) and clears upper
# vector halves with vzeroupper before returning.
    .intel_syntax noprefix
    .text
    .globl  argmax_f32
    .type   argmax_f32, @function
    .p2align 4
argmax_f32:
    vpternlogd zmm2, zmm2, zmm2, 0xFF       # dirties AVX (bit 2) and ZMM_Hi256 (bit 6)
    vmovss  xmm0, dword ptr [rdi]           # best value so far
    xor     eax, eax                        # its index
    vucomiss xmm0, xmm0
    jp      .Ldone                          # x[0] is NaN: the first NaN wins
    mov     ecx, 1
.Lloop:
    cmp     rcx, rsi
    jae     .Ldone
    vmovss  xmm1, dword ptr [rdi + rcx*4]
    vucomiss xmm1, xmm1
    jp      .Lnan
    vucomiss xmm1, xmm0
    jbe     .Lnext                          # only a strictly greater value replaces the best
    vmovaps xmm0, xmm1
    mov     rax, rcx
.Lnext:
    inc     rcx
    jmp     .Lloop
.Lnan:
    mov     rax, rcx
.Ldone:
    vzeroupper                              # clear YMM/ZMM upper halves before returning
    ret

    .section .note.GNU-stack,"",@progbits
