# expit_inexact_f64 attempts (x86_64)

Clean-room IEEE-754 double-precision logistic sigmoid (`scipy.special.expit`) within 3 ULP, no lookup table, no dependency on any C library or SciPy.

## 1. Initial implementation: AVX2+FMA negated Cody-Waite `exp(-x)` + reciprocal

- **Idea:** two independent 4-lane AVX2 vectors (8 elements) per iteration. Integer compare `|x| > 708.0` routes `±inf`, `NaN` (integer-quieted with zero FP flags), `x > 708.0` (`1.0`), `x <= -709.78271289338409` (`+0.0`), and the subnormal band via split-exponent `exp(x)`. Fast path reuses `exp_inexact_f64`'s degree-12 minimax polynomial with `FastTwoSum(1.0, r)`, then `1.0 / (1.0 + e)`.
- **check:** verified on GitHub Actions Linux x86-64 CI.
- **Kept:** yes (initial implementation).
