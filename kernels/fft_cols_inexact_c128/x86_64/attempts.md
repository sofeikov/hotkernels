# fft_cols_inexact_c128 (x86_64)

## 1. Initial AVX2+FMA cross-column Stockham radix-4 / radix-2 kernel

- **Idea:** Zero-transpose cross-column Stockham radix-4/2 FFT/IFFT sharing broadcast scalar twiddles (`vbroadcastsd`) across columns (`ymm` 2-col pairs + `xmm` 1-col tail), direct `out`/`scratch` ping-pong for `cols <= 16` and 8-column strips in `scratch` for `cols > 16`.
- **check:** pending native x86-64 verification
- **Kept:** yes
