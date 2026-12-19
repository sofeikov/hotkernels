# argsort_i32 attempts (arm64)

There is no `kernel.s` beside this log: on ARM64 the kernel ships as its naive C.

**Verdict: ships as its naive C.**

## 1. Initial C implementation

- **Idea:** 32-bit LSD radix sort of int32 keys (sign bit flipped) in 2n scratch words with no pair pass.
- **check:** pending native ARM64 verification
- **compare:** n/a: ships as C (no `kernel.s`)
- **Kept:** yes
- **Notes:** Mirrors the 64-bit counterpart in `kernels/`.
