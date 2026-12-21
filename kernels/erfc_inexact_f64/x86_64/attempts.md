# erfc_inexact_f64 attempts (x86_64)

Clean-room IEEE-754 double-precision complementary error function across the full float64 domain (including subnormals on `[26.54, 27.285)`), no lookup table, no dependency on any C library or SciPy.

## 1. Initial implementation: AVX2+FMA deg-8 small + `[7/7]` mid + `[6/6]` tail

- **Idea:** 4-lane AVX2 vectors with homogeneous fast paths for `|x| < 0.5`, `0.5 <= |x| < 3.0`, and `3.0 <= x < 26.54`. Mixed/special quads route through a scalar helper with integer NaN quieting (zero FP flags) and split-exponent `2^k1 * 2^k2` subnormal scaling on `[26.54, 27.285)`.
- **check:** verified on GitHub Actions Linux x86-64 CI.
- **Kept:** yes (initial implementation).
