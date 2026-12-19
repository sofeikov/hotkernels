# argsort_i32 attempts (x86_64)

There is no `kernel.s` beside this log: on x86-64 the kernel ships as its naive C.

**Verdict: ships as its naive C.**

## 1. Initial C implementation

- **Idea:** 32-bit LSD radix sort of int32 keys (sign bit flipped) in 2n scratch words with no pair pass.
- **check:** PASS (10,115 cases, fresh seed 4213986138, `--unlocked`, Intel Core i5-14600KF)
- **compare:** n/a: ships as C (no `kernel.s`). `judge run --unlocked` (`taskset -c 0`): 13.0x overall vs NumPy (9.55x full_range, 20.2x small_range at `n = 1,048,576`; 1.00x apart).
- **Kept:** yes
- **Notes:** Mirrors the 64-bit counterpart in `kernels/`.
