; ___chkstk_darwin with a size loaded from memory, which the rule cannot
; read. Must be flagged.
	.section	__TEXT,__text,regular,pure_instructions
	.globl	_k
	.p2align	2
_k:                                     ; @k
; %bb.0:
	stp	x29, x30, [sp, #-16]!           ; 16-byte Folded Spill
	mov	x29, sp
	ldr	x9, [x0]
	adrp	x16, ___chkstk_darwin@GOTPAGE
	ldr	x16, [x16, ___chkstk_darwin@GOTPAGEOFF]
	blr	x16
	sub	sp, sp, #8, lsl #12             ; =32768
	add	sp, sp, #8, lsl #12             ; =32768
	ldp	x29, x30, [sp], #16             ; 16-byte Folded Reload
	ret
.subsections_via_symbols
