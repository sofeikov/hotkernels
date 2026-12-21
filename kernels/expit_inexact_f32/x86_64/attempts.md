# expit_inexact_f32 attempts (x86_64)

Clean-room IEEE-754 single-precision logistic sigmoid (`scipy.special.expit`) within 3 ULP, no lookup table, no dependency on any C library or SciPy.

## 1. Initial implementation: AVX2+FMA negated Cody-Waite `exp(-x)` + reciprocal

- **Idea:** two independent 8-lane AVX2 vectors (16 elements) per iteration. Integer compare `|x| > 87.0f` routes `±inf`, `NaN` (integer-quieted with zero FP flags), `x > 87.0f` (`1.0f`), `x <= -88.7228394f` (`+0.0f`), and the subnormal band (`float64` `exp(x)` narrowed to `float32`). Fast path reuses `exp_inexact_f32`'s degree-6 minimax polynomial, then `1.0f / (1.0f + e)`.
- **check:** verified on GitHub Actions Linux x86-64 CI.
- **Kept:** yes (initial implementation).
