# fft_inexact_c64 (x86_64)

## 1. Initial AVX2+FMA single-precision Stockham radix-4 / radix-2 kernel

- **Idea:** Out-of-place auto-sorting Stockham radix-4/2 complex64 FFT/IFFT processing 4 interleaved complex64 per `ymm` (`vmovsldup`/`vmovshdup` + `vpermilps` + `vfmaddsub231ps`), with `xmm` Stage-0 path for `n = 8` and `0x70000000` float32 exponent decline.
- **check:** pass (`4,434 cases`, Intel Core i5-14600KF, NumPy 2.5.5)
- **vs naive C / NumPy:** `3.07x` overall vs naive C (`4.84x` at `1,024`, `3.17x` at `16,384`, `2.98x` at `65,536`, `1.61x` at `262,144`, `1.49x` at `1,048,576`, under noisy load `31.77 -> 27.27`) and `18.6x` overall vs NumPy (`780x` at `16`, `12.4x` at `1,024`, `11.5x` at `65,536`, `6.02x` at `1,048,576`); close placement `0.91x` overall (`0.66x` at `16,384`).
- **Kept:** yes
