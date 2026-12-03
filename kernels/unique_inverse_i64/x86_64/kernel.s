.intel_syntax noprefix
# void unique_inverse_i64(const int64_t *x, const int64_t *table, int64_t *out,
#                         size_t n, int64_t lo, size_t span);
#
# rdi = x, rsi = table, rdx = out, rcx = n, r8 = lo, r9 = span.
# out[i] = table[x[i] - lo] when x[i] - lo, as an unsigned 64-bit number, is
# below span, and -1 otherwise. An element below lo wraps to a huge
# difference and fails the same test as one at or past lo + span, so no
# entry outside table is ever read, whatever the data.
#
# AVX2 has no unsigned 64-bit compare, so both sides are moved by 2^63 (the
# sign bit flipped) and compared signed: d < span unsigned exactly when
# (d ^ 2^63) < (span ^ 2^63) signed. (x - lo) ^ 2^63 is x - (lo ^ 2^63), one
# subtraction from x.
#
# Two paths, chosen once per call:
#
#   identity   table[j] == j for every j < span, which is the table of a
#              range whose every value is present: labels 0 and 1, or 0 to
#              9 with each class seen. Then out[i] is x[i] - lo itself, or
#              -1, and no entry is read: the difference or'ed with the
#              result of the compare "outside the range", all ones there.
#              Taken when span <= n, so that testing the table costs at most
#              a pass of n.
#   lookup     a gather of four entries per vector, masked by the compare
#              "inside the range"; a lane outside it reads nothing and keeps
#              the -1 the destination starts with.
#
# Both paths do VECS vectors of four per step, all loaded before any is
# stored, and then one vector at a time. The identity path loads the next
# step's vectors before it stores this step's: with the output 16 bytes
# behind the input within a page, the store to out[i] has the low twelve
# bits of x[i + 2], and a load after it of that address waits for it. The
# gather path has no registers for a second step, and waits longer on its
# gathers than on that. The last vector ends exactly at n
# and overlaps the one before, writing the same values again. Fewer than
# four elements go one at a time with no branch: cmov to entry 0, which
# exists since span >= 1, and cmov of -1 after the load.

# Elements per vector, bytes per vector.
.set LANES, 4
.set VBYTES, 32
# Vectors per step of the main loops.
.set VECS, 4
.set STEP, VECS * LANES
.set STEP_BYTES, VECS * VBYTES

# Registers that hold constants through a call:
#   ymm15  lo in each lane
#   ymm14  lo ^ 2^63 in each lane
#   ymm13  span ^ 2^63 in each lane: the bound of "inside"
#   ymm12  (span - 1) ^ 2^63 in each lane: the bound of "outside"

# out vector \r = x - lo, or -1 outside the range, for the x vector in \r.
# Uses \t.
.macro IDENTITY r, t
    vpsubq      \t, \r, ymm14
    vpsubq      \r, \r, ymm15
    vpcmpgtq    \t, \t, ymm12
    vpor        \r, \r, \t
.endm

# out vector \o = x - lo, or -1 outside the range, for the x vector in \x,
# which is kept. Uses \t.
.macro IDENTITY2 x, o, t
    vpsubq      \t, \x, ymm14
    vpsubq      \o, \x, ymm15
    vpcmpgtq    \t, \t, ymm12
    vpor        \o, \o, \t
.endm

# out vector \g = table[x - lo], or -1 outside the range, for the x vector in
# \r. Uses \m.
.macro LOOKUP r, m, g
    vpsubq      \m, \r, ymm14
    vpsubq      \r, \r, ymm15
    vpcmpgtq    \m, ymm13, \m
    vpcmpeqq    \g, \g, \g
    vpgatherqq  \g, [rsi + \r * 8], \m
.endm

.text
.globl unique_inverse_i64
.type unique_inverse_i64, @function
.p2align 4
unique_inverse_i64:
    test        rcx, rcx
    jz          .Lret
    cmp         rcx, LANES
    jb          .Lscalar

    # The constants.
    movabs      rax, 0x8000000000000000
    vmovq       xmm15, r8
    vpbroadcastq ymm15, xmm15
    mov         r10, r8
    xor         r10, rax
    vmovq       xmm14, r10
    vpbroadcastq ymm14, xmm14
    mov         r10, r9
    xor         r10, rax
    vmovq       xmm13, r10
    vpbroadcastq ymm13, xmm13
    lea         r10, [r9 - 1]
    xor         r10, rax
    vmovq       xmm12, r10
    vpbroadcastq ymm12, xmm12

    # Is the table the identity? Stop at the first entry that is not.
    cmp         r9, rcx
    ja          .Llookup
    xor         eax, eax
    mov         r10, r9
    and         r10, -LANES
    jz          .Ltest_tail
    vmovdqu     ymm0, [rip + .Liota]
    vpbroadcastq ymm1, [rip + .Llanes]
.Ltest_vec:
    vpcmpeqq    ymm2, ymm0, [rsi + rax * 8]
    vmovmskpd   r11d, ymm2
    cmp         r11d, 15
    jne         .Llookup
    vpaddq      ymm0, ymm0, ymm1
    add         rax, LANES
    cmp         rax, r10
    jb          .Ltest_vec
.Ltest_tail:
    cmp         rax, r9
    jae         .Lidentity
    cmp         [rsi + rax * 8], rax
    jne         .Llookup
    inc         rax
    jmp         .Ltest_tail

    # ---- Identity -----------------------------------------------------
.Lidentity:
    lea         r10, [rdi + rcx * 8 - VBYTES]
    lea         r11, [rdx + rcx * 8 - VBYTES]
    sub         rcx, STEP
    jb          .Lid_rest
    vmovdqu     ymm0, [rdi]
    vmovdqu     ymm1, [rdi + VBYTES]
    vmovdqu     ymm2, [rdi + 2 * VBYTES]
    vmovdqu     ymm3, [rdi + 3 * VBYTES]
.p2align 4
.Lid_loop:
    # ymm0 to ymm3 hold this step's elements; the next step's are loaded
    # before this step's results are stored.
    IDENTITY2   ymm0, ymm4, ymm8
    IDENTITY2   ymm1, ymm5, ymm9
    IDENTITY2   ymm2, ymm6, ymm10
    IDENTITY2   ymm3, ymm7, ymm11
    sub         rcx, STEP
    jb          .Lid_end
    vmovdqu     ymm0, [rdi + STEP_BYTES]
    vmovdqu     ymm1, [rdi + STEP_BYTES + VBYTES]
    vmovdqu     ymm2, [rdi + STEP_BYTES + 2 * VBYTES]
    vmovdqu     ymm3, [rdi + STEP_BYTES + 3 * VBYTES]
    vmovdqu     [rdx], ymm4
    vmovdqu     [rdx + VBYTES], ymm5
    vmovdqu     [rdx + 2 * VBYTES], ymm6
    vmovdqu     [rdx + 3 * VBYTES], ymm7
    add         rdi, STEP_BYTES
    add         rdx, STEP_BYTES
    jmp         .Lid_loop
.Lid_end:
    vmovdqu     [rdx], ymm4
    vmovdqu     [rdx + VBYTES], ymm5
    vmovdqu     [rdx + 2 * VBYTES], ymm6
    vmovdqu     [rdx + 3 * VBYTES], ymm7
    add         rdi, STEP_BYTES
    add         rdx, STEP_BYTES
.Lid_rest:
    add         rcx, STEP - LANES
    js          .Lid_last
.Lid_one:
    vmovdqu     ymm0, [rdi]
    IDENTITY    ymm0, ymm4
    vmovdqu     [rdx], ymm0
    add         rdi, VBYTES
    add         rdx, VBYTES
    sub         rcx, LANES
    jae         .Lid_one
.Lid_last:
    vmovdqu     ymm0, [r10]
    IDENTITY    ymm0, ymm4
    vmovdqu     [r11], ymm0
    vzeroupper
    ret

    # ---- Lookup -------------------------------------------------------
.Llookup:
    lea         r10, [rdi + rcx * 8 - VBYTES]
    lea         r11, [rdx + rcx * 8 - VBYTES]
    sub         rcx, STEP
    jb          .Llk_rest
.p2align 4
.Llk_loop:
    vmovdqu     ymm0, [rdi]
    vmovdqu     ymm1, [rdi + VBYTES]
    vmovdqu     ymm2, [rdi + 2 * VBYTES]
    vmovdqu     ymm3, [rdi + 3 * VBYTES]
    LOOKUP      ymm0, ymm4, ymm8
    LOOKUP      ymm1, ymm5, ymm9
    LOOKUP      ymm2, ymm6, ymm10
    LOOKUP      ymm3, ymm7, ymm11
    vmovdqu     [rdx], ymm8
    vmovdqu     [rdx + VBYTES], ymm9
    vmovdqu     [rdx + 2 * VBYTES], ymm10
    vmovdqu     [rdx + 3 * VBYTES], ymm11
    add         rdi, STEP_BYTES
    add         rdx, STEP_BYTES
    sub         rcx, STEP
    jae         .Llk_loop
.Llk_rest:
    add         rcx, STEP - LANES
    js          .Llk_last
.Llk_one:
    vmovdqu     ymm0, [rdi]
    LOOKUP      ymm0, ymm4, ymm8
    vmovdqu     [rdx], ymm8
    add         rdi, VBYTES
    add         rdx, VBYTES
    sub         rcx, LANES
    jae         .Llk_one
.Llk_last:
    vmovdqu     ymm0, [r10]
    LOOKUP      ymm0, ymm4, ymm8
    vmovdqu     [r11], ymm8
    vzeroupper
    ret

    # ---- Fewer than four elements, one at a time ----------------------
.Lscalar:
    xor         r10d, r10d
    mov         r11, -1
.Ls_loop:
    mov         rax, [rdi]
    sub         rax, r8
    cmp         rax, r9
    cmovae      rax, r10
    mov         rax, [rsi + rax * 8]
    cmovae      rax, r11
    mov         [rdx], rax
    add         rdi, 8
    add         rdx, 8
    dec         rcx
    jnz         .Ls_loop
.Lret:
    ret
.size unique_inverse_i64, . - unique_inverse_i64

.section .rodata
.p2align 5
# The first identity vector, and the step from one to the next.
.Liota:
    .quad 0, 1, 2, 3
.Llanes:
    .quad LANES

.section .note.GNU-stack,"",@progbits
