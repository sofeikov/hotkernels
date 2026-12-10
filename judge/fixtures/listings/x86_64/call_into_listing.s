# A call to a function of the listing, which lowers two pages at once; and
# calls to functions outside it, which are not followed. Must be flagged.
	.intel_syntax noprefix
	.text
	.globl	k
	.p2align	4
	.type	k,@function
k:                                      # @k
# %bb.0:
	push	rbx
	call	memset@PLT
	call	helper
	pop	rbx
	jmp	memcpy@PLT                      # TAILCALL
.Lfunc_end0:
	.size	k, .Lfunc_end0-k
	.p2align	4
	.type	helper,@function
helper:                                 # @helper
# %bb.0:
	sub	rsp, 8192
	mov	qword ptr [rsp], 0
	add	rsp, 8192
	ret
.Lfunc_end1:
	.size	helper, .Lfunc_end1-helper
	.section	".note.GNU-stack","",@progbits
