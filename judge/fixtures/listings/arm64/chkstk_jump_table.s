; A frame of 32 KB probed by ___chkstk_darwin, as Apple's clang probes one,
; then a jump table inside it. Must pass.
	.section	__TEXT,__text,regular,pure_instructions
	.globl	_k
	.p2align	2
_k:                                     ; @k
	.cfi_startproc
; %bb.0:
	stp	x29, x30, [sp, #-16]!           ; 16-byte Folded Spill
	mov	x29, sp
	mov	w9, #32784                      ; =0x8010
Lloh0:
	adrp	x16, ___chkstk_darwin@GOTPAGE
Lloh1:
	ldr	x16, [x16, ___chkstk_darwin@GOTPAGEOFF]
	blr	x16
	sub	sp, sp, #8, lsl #12             ; =32768
	sub	sp, sp, #16
	and	x8, x0, #0x1
Lloh2:
	adrp	x10, lJTI0_0@PAGE
Lloh3:
	add	x10, x10, lJTI0_0@PAGEOFF
	adr	x11, LBB0_1
	ldrb	w12, [x10, x8]
	add	x11, x11, x12, lsl #2
	br	x11
LBB0_1:
	str	x0, [sp, #8]
	b	LBB0_3
LBB0_2:
	str	x1, [sp, #8]
LBB0_3:
	add	sp, sp, #8, lsl #12             ; =32768
	add	sp, sp, #16
	ldp	x29, x30, [sp], #16             ; 16-byte Folded Reload
	ret
	.loh AdrpLdrGot	Lloh0, Lloh1
	.loh AdrpAdd	Lloh2, Lloh3
	.cfi_endproc
	.section	__TEXT,__const
lJTI0_0:
	.byte	(LBB0_1-LBB0_1)>>2
	.byte	(LBB0_2-LBB0_1)>>2
.subsections_via_symbols
