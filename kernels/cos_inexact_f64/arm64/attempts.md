# cos_inexact_f64 attempts (arm64)

All runs on an Apple M1 Pro (performance cores), with `--unlocked` since the kernel is new (`docs/lazy-inexact-design.md`). Clean-room IEEE-754 double-precision `cos` within 1 ULP of NumPy, no dependency on any C library.

## 1. Baseline: 2-vector NEON 3-term Cody-Waite + Knuth TwoSum + 192-bit Payne-Hanek fallback

- **Idea:** two independent 2-lane NEON vectors (4 elements) per iteration. Fast path for `|x| == 0 || 2^-200 <= |x| < 2^20`: 3-term Cody-Waite reduction mod `pi/2` with Knuth TwoSum compensation into `(rh, rl)`, degree-17 sine and degree-18 cosine Taylor polynomials (2-way Horner in `r^2`) with TwoProd on `r^2` and `r^3` and FastTwoSum on `1 - 0.5*r^2`, then branchless quadrant select (`q = k_magic & 3`). Scalar fallback uses 192-bit Payne-Hanek for `|x| >= 2^20` (up to `DBL_MAX`), exact `1.0` with no flags for `0 < |x| < 2^-200`, `NaN + FE_INVALID` for `±inf`, and quieted NaN for NaNs.
- **check:** pass, 35,780 cases.
- **compare:** n/a (first version). `run`: 1.82x [1.77 – 1.87] over naive C overall, 2.76x [2.74 – 2.78] over NumPy. Random at 1,048,576: 3.53 ms vs 8.32 ms NumPy (2.35x); at 16,777,216: 56.55 ms vs 133.08 ms NumPy (2.35x). Solar at 1,048,576: 3.51 ms vs 8.39 ms NumPy (2.39x); at 16,777,216: 56.30 ms vs 134.00 ms NumPy (2.38x). Close placement: 1.00x.
- **Kept:** yes

## 2. Branchless unified single-polynomial fast path

- **Idea:** drop TwoProd on `r^2` and `r^3`, keep exact Knuth TwoSum + FastTwoSum Cody-Waite into `(r, rl)`, and blend the 8 degree-7 polynomial coefficients `(s_i, c_i)` per lane by `q & 1` so only one 2-way Horner polynomial runs per vector instead of two, finishing with blended `(base, mult, corr)` (`base + fma(mult, p, corr)`). Cuts FP ops per vector nearly in half while staying `<= 1 ULP` across 10M tested inputs and all 35,780 judge cases.
- **check:** pass, 35,780 cases.
- **compare:** `run`: 2.49x [2.44 – 2.54] over naive C overall, 3.81x [3.79 – 3.82] over NumPy (up from 2.76x). Random at 1,048,576: 2.52 ms vs 8.29 ms NumPy (3.27x); at 16,777,216: 40.78 ms vs 132.55 ms NumPy (3.25x). Solar at 1,048,576: 2.53 ms vs 8.35 ms NumPy (3.29x); at 16,777,216: 40.70 ms vs 133.93 ms NumPy (3.29x). Close placement: 1.00x.
- **Kept:** yes
