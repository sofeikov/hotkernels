# unique_inverse_i32 attempts (x86_64)

There is no `kernel.s` beside this log: on x86-64 the kernel ships as its naive C.

**Verdict: ships as its naive C.**

## 1. Initial C implementation

- **Idea:** Direct rank lookup table[offset] with -1 for values outside [lo, lo + span).
- **check:** PASS (61,968 cases, fresh seed 1328558213, `--unlocked`, Intel Core i5-14600KF)
- **compare:** n/a: ships as C (no `kernel.s`). `judge run --unlocked` (`taskset -c 0`): 50.0x overall vs NumPy (10.9x–17.0x at `n = 1,048,576`; 1.00x apart).
- **Kept:** yes
- **Notes:** Mirrors the 64-bit counterpart in `kernels/`.
