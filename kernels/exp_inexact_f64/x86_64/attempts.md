# exp_inexact_f64 attempts (x86_64)

All runs on an Intel Core i5-14600KF (P-core, AVX2 + FMA), with `--unlocked` since the kernel is new (`docs/lazy-inexact-design.md`). Clean-room IEEE-754 double-precision `exp` within 1 ULP of NumPy, no lookup table, no dependency on any C library.

## 1. Baseline: clean-room 4-lane AVX2 + FMA with `FastTwoSum(1.0, r)`

- **Idea:** 4 elements (1 `ymm` vector) per iteration, zero stack spills. Fast path for `|x| <= 708.0`: `k_magic = fma(x, INV_LN2, 1.5*2^52 + 1023)` gives both `k = k_magic - MAGIC_BIAS` and `scale = k_magic << 52` directly; 2-term Cody-Waite `r = fma(-k, LN2_HI, x) - k * LN2_LO`; `FastTwoSum(1.0, r)` plus exact `c2 = 0.5` and degree-12 Chebyshev polynomial `c3..c12` (2-way Horner in `r^2`). Scalar fallback handles split-exponent boundary `2^k1 * 2^k2`, overflow (`FE_OVERFLOW`), underflow (`FE_UNDERFLOW`), `±inf`, and NaNs.
- **check:** pass, 35,780 cases.
- **compare:** n/a (first version). `run`: 4.49x [4.46 – 4.52] over naive C overall, 6.33x [6.28 – 6.37] over NumPy. Random at 1,048,576: 539.4 us vs 2.40 ms NumPy (4.46x); at 16,777,216: 12.46 ms vs 47.53 ms NumPy (3.79x). Decay at 1,048,576: 546.1 us vs 2.43 ms NumPy (4.47x); at 16,777,216: 12.57 ms vs 47.78 ms NumPy (3.82x). Close placement: 0.99x overall (0.94x–0.96x in L1/L2, 0.99x–1.07x at >=1M).
- **Kept:** yes
