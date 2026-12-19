# exp_inexact_f32 attempts (arm64)

All runs on an Apple M1 Pro (performance cores), with `--unlocked` since the kernel is new (`docs/float32-math-design.md`). Clean-room IEEE-754 single-precision `exp` within 1 ULP of exact (`<= 3 ULP` vs NumPy), no dependency on any C library.

## 1. Baseline: 2-vector NEON degree-6 minimax + float64 transition-band slow path

- **Idea:** two independent 4-lane NEON vectors (8 elements) per iteration. Fast path (`|x| <= 87.0f`): range reduction with `MAGIC_BIAS = 0x4b40007f`, `LN2_HI = 0x3f317200`, `LN2_LO = 0x35bfbe8e`, and degree-6 minimax polynomial (`c2..c6`) in 2-way Horner form. Slow path handles exact overflow boundary (`0x42b17217` finite vs `0x42b17218` `+inf`), `float64` transition bands `[-104, -87)` and `(87, 88.72284]` for exact subnormal rounding, `±inf`, and NaNs.
- **check:** pass, 35,780 cases. Dense check vs `float64` reference: max 1 ULP, 94.81% exact, 0 > 1 ULP.
- **run:** 4.62x [4.61 – 4.63] over naive C overall, 7.23x [7.21 – 7.25] over NumPy. Random at 1,048,576: 360.2 us vs 1.80 ms NumPy (4.98x) and 1.70 ms naive C (4.72x); at 16,777,216: 5.86 ms vs 28.73 ms NumPy (4.92x). Decay at 1,048,576: 360.2 us vs 1.79 ms NumPy (4.97x) and 1.70 ms naive C (4.72x); at 16,777,216: 5.76 ms vs 28.24 ms NumPy (4.90x). Close placement: 1.00x.
- **Kept:** yes
