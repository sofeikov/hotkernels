# argsort_f32 attempts (x86_64)

There is no `kernel.s` beside this log: on x86-64 the kernel ships as its naive C.

**Verdict: ships as its naive C.**

## 1. Initial C implementation

- **Idea:** 32-bit LSD radix sort of float32 keys in 2n scratch words with no pair pass (at most 3 passes of 11 bits for n >= 2048, 4 passes of 8 bits below).
- **check:** pending native x86-64 verification
- **compare:** n/a: ships as C (no `kernel.s`)
- **Kept:** yes
- **Notes:** Mirrors the 64-bit counterpart in `kernels/`.
