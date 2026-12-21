# erf_inexact_f64 attempts (x86_64)

Clean-room IEEE-754 double-precision error function (`scipy.special.erf`) within 6 ULP of SciPy (`<= 1-2 ULP` from exact), no lookup table, no dependency on any C library or SciPy.

## 1. Initial implementation: AVX2+FMA deg-11 polynomial + `[6/7]` `erfcx` tail

- **Idea:** 4-lane AVX2 vectors with homogeneous fast paths for all-small and all-tail vectors and masked blending for mixed/special lanes. Pre-FP integer classification quiets NaNs with zero FP flags. Tail uses exact `TwoProd(a, a)` and Cody-Waite degree-12 `exp` with `FastTwoSum(1.0, r)`.
- **check:** verified on GitHub Actions Linux x86-64 CI.
- **Kept:** yes (initial implementation).
