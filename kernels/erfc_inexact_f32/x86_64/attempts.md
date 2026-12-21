# erfc_inexact_f32 attempts (x86_64)

Clean-room IEEE-754 single-precision complementary error function (`scipy.special.erfc`) within 2 ULP, no lookup table, no dependency on any C library or SciPy.

## 1. Initial implementation: AVX2+FMA `f32` deg-4 small + `f64` `[4/5]` tail

- **Idea:** 4-lane `f32` fast path for `|x| < 0.5f` and 4-lane `f64` (`vcvtps2pd` / `vcvtpd2ps`) `[4/5]` `erfcx` + degree-8 `exp` fast path for `0.5f <= |x| < 10.0541954f`. Mixed/special quads route through a scalar helper with integer NaN quieting (zero FP flags).
- **check:** verified on GitHub Actions Linux x86-64 CI.
- **Kept:** yes (initial implementation).
