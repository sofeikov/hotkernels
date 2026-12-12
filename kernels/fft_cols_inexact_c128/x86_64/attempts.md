# fft_cols_inexact_c128 (x86_64)

## 1. Initial AVX2+FMA cross-column Stockham radix-4 / radix-2 kernel

- **Idea:** Zero-transpose cross-column Stockham radix-4/2 FFT/IFFT sharing broadcast scalar twiddles (`vbroadcastsd`) across columns (`ymm` 2-col pairs + `xmm` 1-col tail), direct `out`/`scratch` ping-pong for `cols <= 16` and 8-column strips in `scratch` for `cols > 16`.
- **check:** pass (`8,060 cases`, Intel Core i5-14600KF, NumPy 2.5.5)
- **vs naive C / NumPy:** `1.53x` overall vs naive C (`1.42x` at default `cols=8`, `1.94x` at `cols_4`, `1.42x` at `cols_16`, `1.42x` at `ifft_forward`) and `2.77x` overall vs NumPy (`2.75x` at `cols=8`: `39.0x` at `n=16` to `1.64x` at `65,536`, note high machine load `17.32 -> 11.73`); close placement `0.94x` overall (`0.56x` at `1,024` due to 4K L1D aliasing).
- **Kept:** yes
