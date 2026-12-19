# arctan2_inexact_f32 attempts (arm64)

All runs on an Apple M1 Pro (performance cores), with `--unlocked` since the kernel is new (`docs/float32-math-design.md`). Clean-room IEEE-754 single-precision `arctan2` within 1 ULP of exact (`<= 2 ULP` vs NumPy), no dependency on any C library.

## 1. Baseline: 2-vector NEON degree-9 odd minimax + float64 promotion slow path

- **Idea:** mirrors `atan2_inexact_f64` in single precision: two independent 4-lane NEON vectors (8 elements) per iteration. Fast path uses `LO_B = 2^-60`, `HI_B = 2^60`, `MAX_DIFF = 30 << 23`, `TAN_PI8 = 0x3ed413cd`, degree-9 odd minimax polynomial with `r_lo` compensation, `PI4_HI = 0x3f490fdb`, `PI4_LO = 0xb2bbbd2e`, and correctly-rounded `PI_F = 0x40490fdb`. Slow path promotes extreme/special pairs to `float64` or handles exact zeros, infinities, and NaNs.
- **check:** pass, 88,797 cases. Dense check vs `float64` reference: max 1 ULP, 93.12% exact, 0 > 1 ULP across 1,506,000 finite pairs; NaN/Inf exact.
- **run:** 6.58x [6.51 – 6.66] over naive C overall, 10.43x [10.31 – 10.54] over NumPy. Random at 1,048,576: 1.28 ms vs 10.99 ms NumPy (8.64x) and 10.77 ms naive C (8.48x); at 16,777,216: 20.26 ms vs 174.74 ms NumPy (8.61x). Gradients at 1,048,576: 1.27 ms vs 12.35 ms NumPy (9.68x) and 12.06 ms naive C (9.50x); at 16,777,216: 20.31 ms vs 194.83 ms NumPy (10.15x). Close placement: 1.00x.
- **Kept:** yes
