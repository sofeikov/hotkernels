# fft_inexact_c128 (arm64)

## 1. Initial NEON Stockham radix-4 / radix-2 kernel

- **Idea:** Out-of-place auto-sorting Stockham radix-4 with trailing radix-2 for odd `log2(n)`, stage-packed unit-stride twiddles, `ld2`/`st2` hardware deinterleave/reinterleave (2 complex128 per iteration), separate intermediate (unscaled) and final (scaled + optional conjugate) loops, and branchless Stage-0 integer exponent check (`and` + `umax.4s`) declining on biased exponent `>= 0x700` without touching FP flags.
- **check:** pass (4,434 cases)
- **bench (Apple M1 Pro, load ~4):** 1.34x over `-O3` naive C overall (1.28x–1.40x across sizes), 4.59x over NumPy overall (1.76x–2.38x at 1,024–1,048,576, 5.63x–156x at 16–256). Close placement: 0.99x overall.
- **Kept:** yes
- **Notes:** Zero callee-saved FP registers touched; 80-byte integer save frame.
