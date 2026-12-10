# Two pages lowered in a probing loop, as clang's -fstack-clash-protection
# lowers them, 64 bytes more, then a jump table dispatched 64 bytes below the
# last touch. Must pass when an indirect branch reaches the table's targets;
# read as an assembly kernel's, where it reaches every instruction, the head
# of the loop gets those 64 bytes and a page more.
	.intel_syntax noprefix
	.text
	.globl	k
	.p2align	4
	.type	k,@function
k:                                      # @k
	.cfi_startproc
# %bb.0:
	push	rbx
	mov	r11, rsp
	sub	r11, 8192
.LBB0_1:                                # =>This Inner Loop Header: Depth=1
	sub	rsp, 4096
	mov	qword ptr [rsp], 0
	cmp	rsp, r11
	jne	.LBB0_1
# %bb.2:
	sub	rsp, 64
	and	edi, 1
	lea	rax, [rip + .LJTI0_0]
	movsxd	rcx, dword ptr [rax + 4*rdi]
	add	rcx, rax
	jmp	rcx
.LBB0_3:
	mov	dword ptr [rsp + 64], 1
	jmp	.LBB0_5
.LBB0_4:
	mov	dword ptr [rsp + 72], 2
.LBB0_5:
	add	rsp, 8256
	pop	rbx
	ret
.Lfunc_end0:
	.size	k, .Lfunc_end0-k
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	2, 0x0
.LJTI0_0:
	.long	.LBB0_3-.LJTI0_0
	.long	.LBB0_4-.LJTI0_0
	.section	".note.GNU-stack","",@progbits
