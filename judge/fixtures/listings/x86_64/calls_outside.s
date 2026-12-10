# Calls and a tail call to functions outside the listing, from a small frame.
# They are not followed, and the return address each call stores is a touch.
# Must pass.
	.intel_syntax noprefix
	.text
	.globl	k
	.p2align	4
	.type	k,@function
k:                                      # @k
# %bb.0:
	push	rbx
	sub	rsp, 912
	call	memset@PLT
	call	atan2@PLT
	add	rsp, 912
	pop	rbx
	jmp	memcpy@PLT                      # TAILCALL
.Lfunc_end0:
	.size	k, .Lfunc_end0-k
	.section	".note.GNU-stack","",@progbits
