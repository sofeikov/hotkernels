# erf_inexact_f32 attempts (x86_64)

Clean-room IEEE-754 single-precision error function (`scipy.special.erf`) within 2 ULP of SciPy, no lookup table, no dependency on any C library or SciPy.

## 1. Initial implementation: AVX2+FMA deg-5 polynomial + `[3/4]` `erfcx` tail

- **Idea:** 8-lane AVX2 vectors with homogeneous fast paths for all-small and all-tail vectors and masked blending for mixed/special lanes. Pre-FP integer classification quiets NaNs with zero FP flags. Tail uses exact `TwoProd(a, a)` and degree-6 Cody-Waite `exp`.
- **check:** verified on GitHub Actions Linux x86-64 CI.
- **Kept:** yes (initial implementation).
