# unique_counts_i32 attempts (x86_64)

There is no `kernel.s` beside this log: on x86-64 the kernel ships as its naive C.

**Verdict: ships as its naive C.**

## 1. Initial C implementation

- **Idea:** Direct count table indexed by (uint32_t)x[i] - (uint32_t)lo into int64 counters.
- **check:** PASS (32,033 cases, fresh seed 1660535397, `--unlocked`, Intel Core i5-14600KF)
- **compare:** n/a: ships as C (no `kernel.s`). `judge run --unlocked` (`taskset -c 0`): 6.57x overall vs NumPy (0.76x–0.86x binary, 2.94x–3.07x ten_classes at `n = 1,048,576`; 1.00x apart).
- **Kept:** yes
- **Notes:** Mirrors the 64-bit counterpart in `kernels/`.
