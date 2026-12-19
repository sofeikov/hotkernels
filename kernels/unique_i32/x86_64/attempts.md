# unique_i32 attempts (x86_64)

There is no `kernel.s` beside this log: on x86-64 the kernel ships as its naive C.

**Verdict: ships as its naive C.**

## 1. Initial C implementation

- **Idea:** Direct presence table in the scratch output buffer, compacted to ascending int32 values.
- **check:** pending native x86-64 verification
- **compare:** n/a: ships as C (no `kernel.s`)
- **Kept:** yes
- **Notes:** Mirrors the 64-bit counterpart in `kernels/`.
