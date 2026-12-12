# fft_cols_inexact_c128 (arm64)

## 1. Initial NEON cross-column Stockham radix-4 / radix-2 kernel

- **Idea:** Zero-transpose cross-column Stockham radix-4/2 FFT/IFFT sharing broadcast scalar twiddles (`ld2r`) across columns via `ld2`/`st2` pairs and scalar `ldp`/`stp` odd-column tail. Uses direct `out`/`scratch` ping-pong for `cols <= 16` and 8-column strips in `scratch` for `cols > 16`.
- **check:** pass (8,090 cases)
- **bench (Apple M1 Pro, load ~100):** 1.93x over `-O3` naive C overall (`1.46x–2.72x` across sizes and `cols=4, 8, 16`), 2.57x over NumPy overall (`1.09x–53.9x`). Close placement: `1.00x` overall.
- **Kept:** yes
