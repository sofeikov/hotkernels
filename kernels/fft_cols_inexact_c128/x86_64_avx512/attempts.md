# fft_cols_inexact_c128 (x86_64_avx512)

## 1. Initial AVX-512 cross-column Stockham radix-4 / radix-2 kernel

- **Idea:** Zero-transpose cross-column Stockham radix-4/2 broadcasting twiddles across 4 columns per 512-bit `zmm` register (`vbroadcastsd zmm`) with `ymm` 2-col and `xmm` 1-col tails, keeping `w1..w3`, conjugation mask, and scale resident in `zmm24..zmm31` across the row loop.
- **check:** pass (`8,090` cases, native AMD EPYC 9B45 Zen 5 `c4d-standard-8`, `clang 21.1.8`).
- **compare vs x86_64 (Zen 5, load 8.15 -> 7.19, 5 rounds):** `1.113x` (`[1.105, 1.122]`) — **significantly faster** (`random`: `1.10x`, `cols_4`: `1.09x`, `cols_16`: `1.13x`, `ifft_forward`: `1.12x`; up to `1.36x` at `n=64 cols_16`).
- **Kept:** yes
