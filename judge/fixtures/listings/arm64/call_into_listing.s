; A call to a function of the listing, which lowers two pages at once; and
; calls to functions outside it, which are not followed. Must be flagged.
	.section	__TEXT,__text,regular,pure_instructions
	.globl	_k
	.p2align	2
_k:                                     ; @k
; %bb.0:
	stp	x29, x30, [sp, #-16]!           ; 16-byte Folded Spill
	mov	x29, sp
	bl	_bzero
	bl	_helper
	ldp	x29, x30, [sp], #16             ; 16-byte Folded Reload
	b	_memset
	.p2align	2
_helper:                                ; @helper
; %bb.0:
	sub	sp, sp, #2, lsl #12             ; =8192
	str	xzr, [sp]
	add	sp, sp, #2, lsl #12             ; =8192
	ret
.subsections_via_symbols
