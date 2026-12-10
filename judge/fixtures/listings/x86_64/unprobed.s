# The same frame lowered in one step, as without -fstack-clash-protection.
# Must be flagged.
	.intel_syntax noprefix
	.text
	.globl	k
	.p2align	4
	.type	k,@function
k:                                      # @k
# %bb.0:
	push	rbx
	sub	rsp, 8256
	mov	qword ptr [rsp], 0
	add	rsp, 8256
	pop	rbx
	ret
.Lfunc_end0:
	.size	k, .Lfunc_end0-k
	.section	".note.GNU-stack","",@progbits
