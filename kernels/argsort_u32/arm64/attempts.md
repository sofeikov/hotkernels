# argsort_u32 attempts (arm64)

There is no `kernel.s` beside this log: on ARM64 the kernel ships as its naive C.

**Verdict: ships as its naive C.**

## 1. Initial C implementation

- **Idea:** 32-bit LSD radix sort of uint32 keys in 2n scratch words with no pair pass.
- **check:** PASS (10,115 cases, fresh seed 336179924, `--unlocked`, Apple M1 Pro)
- **compare:** n/a: ships as C (no `kernel.s`). `judge run --unlocked`: 26.4x overall vs NumPy (27.7x full_range, 67.1x small_range at `n = 1,048,576`).
- **Kept:** yes
- **Notes:** Mirrors the 64-bit counterpart in `kernels/`.
