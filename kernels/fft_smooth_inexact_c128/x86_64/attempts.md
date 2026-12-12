# fft_smooth_inexact_c128 (x86_64)

## 1. Initial AVX2+FMA mixed-radix 2-3-4-5 Stockham kernel

- **Idea:** Deterministic Stockham factorization (radix-4s, optional radix-2, radix-3s, radix-5s) using AVX2+FMA `ymm` 2-complex128 butterflies (`vpermilpd`/`vmulpd`/`vfmaddsub231pd`) plus 1-element `xmm` tail for odd `n`.
- **check:** pending native x86-64 verification
- **Kept:** yes
