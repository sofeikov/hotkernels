; Two pages lowered in a probing loop, 64 bytes more, then a jump table
; dispatched 64 bytes below the last touch. Must pass when an indirect branch
; reaches the table's targets; read as an assembly kernel's, where it reaches
; every instruction, the head of the loop gets those 64 bytes and a page more.
	.section	__TEXT,__text,regular,pure_instructions
	.globl	_k
	.p2align	2
_k:                                     ; @k
; %bb.0:
	mov	x8, #2                          ; =0x2
LBB0_1:                                 ; =>This Inner Loop Header: Depth=1
	sub	sp, sp, #1, lsl #12             ; =4096
	str	xzr, [sp]
	subs	x8, x8, #1
	b.ne	LBB0_1
; %bb.2:
	sub	sp, sp, #64
	and	x8, x0, #0x1
	adrp	x10, lJTI0_0@PAGE
	add	x10, x10, lJTI0_0@PAGEOFF
	adr	x11, LBB0_3
	ldrb	w12, [x10, x8]
	add	x11, x11, x12, lsl #2
	br	x11
LBB0_3:
	str	x0, [sp, #64]
	b	LBB0_5
LBB0_4:
	str	x1, [sp, #72]
LBB0_5:
	add	sp, sp, #2, lsl #12             ; =8192
	add	sp, sp, #64
	ret
	.section	__TEXT,__const
lJTI0_0:
	.byte	(LBB0_3-LBB0_3)>>2
	.byte	(LBB0_4-LBB0_3)>>2
.subsections_via_symbols
