# argsort_i32 attempts (arm64)

There is no `kernel.s` beside this log: on ARM64 the kernel ships as its naive C.

**Verdict: ships as its naive C.**

## 1. Initial C implementation

- **Idea:** 32-bit LSD radix sort of int32 keys (sign bit flipped) in 2n scratch words with no pair pass.
- **check:** PASS (10,115 cases, fresh seed 2465147878, `--unlocked`, Apple M1 Pro)
- **compare:** n/a: ships as C (no `kernel.s`). `judge run --unlocked`: 24.8x overall vs NumPy (27.3x full_range, 60.6x small_range at `n = 1,048,576`; 1.00x apart).
- **Kept:** yes
- **Notes:** Mirrors the 64-bit counterpart in `kernels/`.
