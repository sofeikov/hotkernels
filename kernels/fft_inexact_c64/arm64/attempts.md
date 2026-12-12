# fft_inexact_c64 (arm64)

## 1. Initial NEON single-precision Stockham radix-4 / radix-2 kernel

- **Idea:** Out-of-place auto-sorting Stockham radix-4/2 complex64 FFT/IFFT with `ld2.4s`/`st2.4s` (4 complex64 per iteration), `2s` Stage-0 path for `n = 8`, and branchless Stage-0 integer exponent check declining on `|v| >= 2^97`, `inf`, or `NaN`.
- **check:** pass (4,434 cases)
- **bench (Apple M1 Pro, load ~48):** 2.53x over `-O3` naive C overall (`2.29x–2.74x`), 10.9x over NumPy overall (`3.61x–416x`). Close placement: `0.98x` overall.
- **Kept:** yes
