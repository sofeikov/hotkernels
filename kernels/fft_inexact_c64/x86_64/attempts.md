# fft_inexact_c64 (x86_64)

## 1. Initial AVX2+FMA single-precision Stockham radix-4 / radix-2 kernel

- **Idea:** Out-of-place auto-sorting Stockham radix-4/2 complex64 FFT/IFFT processing 4 interleaved complex64 per `ymm` (`vmovsldup`/`vmovshdup` + `vpermilps` + `vfmaddsub231ps`), with `xmm` Stage-0 path for `n = 8` and `0x70000000` float32 exponent decline.
- **check:** pending native x86-64 verification
- **Kept:** yes
