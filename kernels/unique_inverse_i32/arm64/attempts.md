# unique_inverse_i32 attempts (arm64)

There is no `kernel.s` beside this log: on ARM64 the kernel ships as its naive C.

**Verdict: ships as its naive C.**

## 1. Initial C implementation

- **Idea:** Direct rank lookup table[offset] with -1 for values outside [lo, lo + span).
- **check:** pending native ARM64 verification
- **compare:** n/a: ships as C (no `kernel.s`)
- **Kept:** yes
- **Notes:** Mirrors the 64-bit counterpart in `kernels/`.
