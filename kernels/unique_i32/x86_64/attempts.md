# unique_i32 attempts (x86_64)

There is no `kernel.s` beside this log: on x86-64 the kernel ships as its naive C.

**Verdict: ships as its naive C.**

## 1. Initial C implementation

- **Idea:** Direct presence table in the scratch output buffer, compacted to ascending int32 values.
- **check:** PASS (28,661 cases, fresh seed 1514436277, `--unlocked`, Intel Core i5-14600KF)
- **compare:** n/a: ships as C (no `kernel.s`). `judge run --unlocked` (`taskset -c 0`): 32.0x overall vs NumPy (23.6x–35.2x at `n = 1,048,576`; 0.99x apart).
- **Kept:** yes
- **Notes:** Mirrors the 64-bit counterpart in `kernels/`.
