# argsort_f32 attempts (x86_64)

There is no `kernel.s` beside this log: on x86-64 the kernel ships as its naive C.

**Verdict: ships as its naive C.**

## 1. Initial C implementation

- **Idea:** 32-bit LSD radix sort of float32 keys in 2n scratch words with no pair pass (at most 3 passes of 11 bits for n >= 2048, 4 passes of 8 bits below).
- **check:** PASS (32,541 cases, fresh seed 1819903737, `--unlocked`, Intel Core i5-14600KF)
- **compare:** n/a: ships as C (no `kernel.s`). `judge run --unlocked` (`taskset -c 0`): 9.63x overall vs NumPy (12.9x uniform, 13.1x scores, 11.4x normal at `n = 1,048,576`; 0.99x apart).
- **Kept:** yes
- **Notes:** Mirrors the 64-bit counterpart in `kernels/`.
