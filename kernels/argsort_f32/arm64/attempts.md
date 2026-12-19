# argsort_f32 attempts (arm64)

There is no `kernel.s` beside this log: on ARM64 the kernel ships as its naive C.

**Verdict: ships as its naive C.**

## 1. Initial C implementation

- **Idea:** 32-bit LSD radix sort of float32 keys in 2n scratch words with no pair pass (at most 3 passes of 11 bits for n >= 2048, 4 passes of 8 bits below).
- **check:** PASS (32,541 cases, fresh seed 2428658425, `--unlocked`, Apple M1 Pro)
- **compare:** n/a: ships as C (no `kernel.s`). `judge run --unlocked`: 16.4x overall vs NumPy (26.0x uniform, 26.2x scores, 27.2x normal at `n = 1,048,576`; 1.00x apart).
- **Kept:** yes
- **Notes:** Mirrors the 64-bit counterpart in `kernels/`.
