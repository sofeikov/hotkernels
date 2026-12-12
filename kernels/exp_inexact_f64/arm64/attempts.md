# exp_inexact_f64 attempts (arm64)

All runs on an Apple M1 Pro (performance cores), with `--unlocked` since the kernel is new (`docs/lazy-inexact-design.md`). Clean-room IEEE-754 double-precision `exp` within 1 ULP of NumPy, no lookup table, no dependency on any C library.

## 1. Baseline: degree-11 Chebyshev polynomial without FastTwoSum

- **Idea:** two independent 2-lane NEON vectors (4 elements) per iteration. Fast path for `|x| <= 708.0`: Cody-Waite reduction `k = round(x / ln2)` via `MAGIC_BIAS = 1.5*2^52 + 1023`, `r = fma(-k, LN2_HI, x) - k * LN2_LO`, degree-11 Chebyshev polynomial on `[-ln2/2, ln2/2]` evaluated via 2-way Horner, and `(1 + r + r^2 * P(r)) * 2^k`. Scalar fallback handles subnormal/overflow boundary (`[-745.1332, -708.0)` and `(708.0, 709.7827]` via split exponent `2^k1 * 2^k2`), `±inf`, and NaNs.
- **check:** fail (wrong result: 2 ULP near `r ≈ -0.343`, where `1 + r ≈ 0.657` cancels a bit and rounding error in `1 + r` combines with polynomial rounding).
- **Kept:** no

## 2. Exact `c2 = 0.5`, degree-12 Chebyshev polynomial, and `FastTwoSum(1.0, r)`

- **Idea:** pin `c2 = 0.5` exactly, fit Chebyshev `c3..c12` on `[-ln2/2, ln2/2]`, and use `FastTwoSum(1.0, r)` (`hi = 1.0 + r; lo = (1.0 - hi) + r`) before adding `r^2 * (0.5 + r * P(r))`, keeping error `< 0.52 ULP` everywhere on `[-708.0, 708.0]`.
- **check:** pass, 35,780 cases.
- **compare:** n/a (first kept version). `run`: 3.08x [2.99 – 3.17] over naive C overall, 4.58x [4.57 – 4.58] over NumPy. Random at 1,048,576: 1.16 ms vs 6.30 ms NumPy (5.43x); at 16,777,216: 18.42 ms vs 100.67 ms NumPy (5.47x). Decay at 1,048,576: 1.15 ms vs 2.70 ms NumPy (2.35x); at 16,777,216: 18.48 ms vs 43.09 ms NumPy (2.34x). Close placement: 1.00x.
- **Kept:** yes
