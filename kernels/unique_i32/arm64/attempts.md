# unique_i32 attempts (arm64)

There is no `kernel.s` beside this log: on ARM64 the kernel ships as its naive C.

**Verdict: ships as its naive C.**

## 1. Initial C implementation

- **Idea:** Direct presence table in the scratch output buffer, compacted to ascending int32 values.
- **check:** PASS (28,661 cases, fresh seed 1406444976, `--unlocked`, Apple M1 Pro)
- **compare:** n/a: ships as C (no `kernel.s`). `judge run --unlocked`: 23.3x overall vs NumPy (19.8x–20.4x at `n = 1,048,576`).
- **Kept:** yes
- **Notes:** Mirrors the 64-bit counterpart in `kernels/`.
