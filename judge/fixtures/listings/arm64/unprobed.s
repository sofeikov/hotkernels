; The same frame lowered in one step, as with -fno-stack-check. Must be flagged.
	.section	__TEXT,__text,regular,pure_instructions
	.globl	_k
	.p2align	2
_k:                                     ; @k
; %bb.0:
	stp	x29, x30, [sp, #-16]!           ; 16-byte Folded Spill
	mov	x29, sp
	sub	sp, sp, #8, lsl #12             ; =32768
	sub	sp, sp, #16
	str	xzr, [sp]
	add	sp, sp, #8, lsl #12             ; =32768
	add	sp, sp, #16
	ldp	x29, x30, [sp], #16             ; 16-byte Folded Reload
	ret
.subsections_via_symbols
