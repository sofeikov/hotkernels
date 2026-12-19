# unique_inverse_i32 attempts (arm64)

There is no `kernel.s` beside this log: on ARM64 the kernel ships as its naive C.

**Verdict: ships as its naive C.**

## 1. Initial C implementation

- **Idea:** Direct rank lookup table[offset] with -1 for values outside [lo, lo + span).
- **check:** PASS (61,968 cases, fresh seed 385569040, `--unlocked`, Apple M1 Pro)
- **compare:** n/a: ships as C (no `kernel.s`). `judge run --unlocked`: 96.1x overall vs NumPy (45.8x–67.7x at `n = 1,048,576`; 1.00x apart).
- **Kept:** yes
- **Notes:** Mirrors the 64-bit counterpart in `kernels/`.
