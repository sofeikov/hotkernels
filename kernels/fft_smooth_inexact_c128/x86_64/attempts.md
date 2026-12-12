# fft_smooth_inexact_c128 (x86_64)

## 1. Initial AVX2+FMA mixed-radix 2-3-4-5 Stockham kernel

- **Idea:** Deterministic Stockham factorization (radix-4s, optional radix-2, radix-3s, radix-5s) using AVX2+FMA `ymm` 2-complex128 butterflies (`vpermilpd`/`vmulpd`/`vfmaddsub231pd`) plus 1-element `xmm` tail for odd `n`.
- **check:** pass (`28,480 cases`, Intel Core i5-14600KF, NumPy 2.5.5)
- **vs naive C / NumPy:** `1.69x` overall vs naive C (`1.07x` at `240,000` up to `2.99x` at `12`, under noisy load `35.88 -> 28.58`) and `6.18x` overall vs NumPy (`196x` at `12`, `3.83x` at `1,000`, `3.52x` at `48,000`, `2.41x` at `240,000`, `1.74x` at `960,000`); close placement `0.95x` overall (`0.69x` at `4,800`).
- **Kept:** yes
