# cos_inexact_f64 attempts (x86_64)

All runs on an Intel Core i5-14600KF (P-core, AVX2 + FMA), with `--unlocked` since the kernel is new (`docs/lazy-inexact-design.md`). Clean-room IEEE-754 double-precision `cos` within 1 ULP of NumPy, no dependency on any C library.

## 1. Baseline: 4-lane AVX2 + FMA 3-term Cody-Waite + Knuth TwoSum + 192-bit Payne-Hanek fallback

- **Idea:** 4 elements (1 `ymm` vector) per iteration, zero stack spills on the fast path (`|x| == 0 || 2^-200 <= |x| < 2^20`). 3-term Cody-Waite reduction mod `pi/2` with Knuth TwoSum compensation into `(rh, rl)`, degree-17 sine and degree-18 cosine Taylor polynomials (2-way Horner in `r^2`) with TwoProd on `r^2` and `r^3` and FastTwoSum on `1 - 0.5*r^2`, and branchless quadrant select (`vblendvpd` + sign XOR). Scalar fallback uses 192-bit Payne-Hanek (`mul`/`shld`/`lzcnt`) for `|x| >= 2^20`, exact `1.0` with no flags for `0 < |x| < 2^-200`, `NaN + FE_INVALID` for `±inf`, and quieted NaN for NaNs.
- **check:** pass, 35,780 cases.
- **compare:** n/a (first version). `run`: 4.50x [4.44 – 4.57] over naive C overall, 7.32x [7.29 – 7.35] over NumPy. Random at 1,048,576: 1.78 ms vs 10.73 ms NumPy (6.04x); at 16,777,216: 28.30 ms vs 181.66 ms NumPy (6.42x). Solar at 1,048,576: 1.76 ms vs 11.85 ms NumPy (6.73x); at 16,777,216: 28.26 ms vs 202.09 ms NumPy (7.16x). Close placement: 0.99x overall.
- **Kept:** yes

## 2. Branchless unified single-polynomial fast path

- **Idea:** drop TwoProd on `r^2` and `r^3`, keep exact Knuth TwoSum + FastTwoSum Cody-Waite into `(r, rl)`, and blend the 8 degree-7 polynomial coefficients `(c_i, s_i)` per lane with `vblendvpd` by `q & 1` so only one 2-way Horner polynomial runs per vector.
- **check:** pass, 35,780 cases.
- **compare:** `run`: 5.20x [5.19 – 5.20] over naive C overall, 8.49x [8.48 – 8.50] over NumPy (up from 7.32x). Random at 1,048,576: 1.56 ms vs 10.84 ms NumPy (6.95x); at 16,777,216: 24.84 ms vs 182.10 ms NumPy (7.34x). Solar at 1,048,576: 1.55 ms vs 12.03 ms NumPy (7.74x); at 16,777,216: 24.76 ms vs 201.53 ms NumPy (8.13x). Close placement: 0.98x overall.
- **Kept:** yes
