# arctan2_inexact_f32 attempts (x86_64)

All runs on an Intel Core i5-14600KF (Linux x86-64, x86-64-v3 AVX2+FMA), with `--unlocked` since the kernel is new (`docs/float32-math-design.md`). Clean-room IEEE-754 single-precision `arctan2` within 1 ULP of exact (`<= 2 ULP` vs NumPy), no dependency on any C library.

## 1. Baseline: 8-lane AVX2+FMA degree-9 odd minimax + float64 promotion slow path

- **Idea:** mirrors `atan2_inexact_f64` in single precision (`.Lvec8`). Fast path uses `LO_B = 2^-60`, `HI_B = 2^60`, `MAX_DIFF = 30 << 23`, `TAN_PI8 = 0x3ed413cd`, degree-9 odd minimax polynomial with `r_lo` compensation, `PI4_HI = 0x3f490fdb`, `PI4_LO = 0xb2bbbd2e`, and correctly-rounded `PI_F = 0x40490fdb`. Slow path promotes extreme/special pairs to `float64` or handles exact zeros, infinities, and NaNs. Fixed one `vpcmpgtd` operand order error (loading `.Llo_b_v` into `ymm7` before comparing) so the file assembles cleanly with GNU binutils.
- **check:** pass, 88,797 cases. Dense check vs `float64` reference: max 1 ULP, 94.51% exact, 0 > 1 ULP across 1,500,000 finite pairs; NaN/Inf exact.
- **run:** 10.84x [10.80 – 10.88] over naive C overall, 11.64x [11.59 – 11.68] over NumPy. Random at 1,048,576: 780.3 us vs 7.05 ms NumPy (8.98x) and 7.51 ms naive C (9.58x); at 16,777,216: 13.47 ms vs 118.36 ms NumPy (8.80x). Gradients at 1,048,576: 825.7 us vs 8.14 ms NumPy (9.82x) and 10.78 ms naive C (12.99x); at 16,777,216: 13.35 ms vs 135.53 ms NumPy (10.17x). Close placement (out 16 bytes behind in): 0.72x vs apart overall (7.04x vs naive C) — 1,048,576: 789.9 us vs 798.1 us apart (1.01x); 4,194,304: 9.72 ms vs 3.33 ms apart (0.34x, 3.11x vs naive C); 16,777,216: 41.59 ms vs 13.35 ms apart (0.32x, 2.90x vs naive C).
- **Kept:** yes
