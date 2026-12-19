# unique_counts_i32 attempts (arm64)

There is no `kernel.s` beside this log: on ARM64 the kernel ships as its naive C.

**Verdict: ships as its naive C.**

## 1. Initial C implementation

- **Idea:** Direct count table indexed by (uint32_t)x[i] - (uint32_t)lo into int64 counters.
- **check:** PASS (32,033 cases, fresh seed 2517618454, `--unlocked`, Apple M1 Pro)
- **compare:** n/a: ships as C (no `kernel.s`). `judge run --unlocked`: 4.96x overall vs NumPy (0.37x binary, 5.28x–5.30x ten_classes at `n = 1,048,576`).
- **Kept:** yes
- **Notes:** Mirrors the 64-bit counterpart in `kernels/`.
