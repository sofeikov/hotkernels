# fft_smooth_inexact_c128 (arm64)

## 1. Initial NEON mixed-radix 2-3-4-5 Stockham kernel

- **Idea:** Deterministic Stockham factorization (radix-4s, optional radix-2, radix-3s, radix-5s) with stage-packed sequential twiddles, vectorized NEON radix-4 Stage 0 (when `q0` is even) and vectorized `ld2`/`st2` butterflies for all subsequent stages (`m >= 2`) plus 1-element scalar tail for odd `n`.
- **check:** pass (28,480 cases)
- **bench (Apple M1 Pro, load ~50):** 1.63x over `-O3` naive C overall (`1.35x–2.81x` across 12 to 960,000), 4.48x over NumPy overall (`1.35x–330x`). Close placement: `0.98x` overall.
- **Kept:** yes
