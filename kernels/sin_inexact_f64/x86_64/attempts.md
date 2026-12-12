# sin_inexact_f64 attempts (x86_64)

All runs on an Intel Core i5-14600KF (P-core, AVX2 + FMA), with `--unlocked` since the kernel is new (`docs/lazy-inexact-design.md`). Clean-room IEEE-754 double-precision `sin` within 1 ULP of NumPy, no dependency on any C library.

## 1. Baseline: 4-lane AVX2 + FMA 3-term Cody-Waite + Knuth TwoSum + 192-bit Payne-Hanek fallback

- **Idea:** 4 elements (1 `ymm` vector) per iteration, zero stack spills on the fast path (`|x| == 0 || 2^-200 <= |x| < 2^20`). 3-term Cody-Waite reduction mod `pi/2` with Knuth TwoSum compensation into `(rh, rl)`, degree-17 sine and degree-18 cosine Taylor polynomials (2-way Horner in `r^2`) with TwoProd on `r^2` and `r^3` and FastTwoSum on `1 - 0.5*r^2`, branchless quadrant select (`vblendvpd` + sign XOR with `-0.0` sign folded in via `vandnpd` + `vorpd`). Scalar fallback uses 192-bit Payne-Hanek (`mul`/`shld`/`lzcnt`) for `|x| >= 2^20`, exact `x` with `FE_UNDERFLOW` for nonzero subnormals, exact `x` with no flags for tiny normals and `±0.0`, `NaN + FE_INVALID` for `±inf`, and quieted NaN for NaNs.
- **check:** pass, 35,780 cases.
- **compare:** n/a (first version). `run`: 4.72x [4.69 – 4.74] over naive C overall, 7.65x [7.60 – 7.69] over NumPy. Random at 1,048,576: 1.79 ms vs 11.91 ms NumPy (6.68x); at 16,777,216: 28.28 ms vs 199.64 ms NumPy (7.04x). Solar at 1,048,576: 1.79 ms vs 11.94 ms NumPy (6.68x); at 16,777,216: 28.22 ms vs 200.51 ms NumPy (7.11x). Close placement: 0.98x overall (0.88x at 16,384, 0.99x at 16M).
- **Kept:** yes

## 2. Branchless unified single-polynomial fast path

- **Idea:** same unified single-polynomial refactor as `cos_inexact_f64` (drop TwoProd on `r^2`/`r^3`, keep Knuth TwoSum + FastTwoSum Cody-Waite, blend `(s_i, c_i)` with `vblendvpd` by `q & 1`, keep `-0.0` sign folded into `neg_mask`).
- **check:** pass, 35,780 cases.
- **compare:** `run`: 5.46x [5.44 – 5.47] over naive C overall, 8.84x [8.79 – 8.89] over NumPy (up from 7.65x). Random at 1,048,576: 1.55 ms vs 11.91 ms NumPy (7.65x); at 16,777,216: 24.86 ms vs 198.99 ms NumPy (8.01x). Solar at 1,048,576: 1.57 ms vs 11.97 ms NumPy (7.62x); at 16,777,216: 24.78 ms vs 200.71 ms NumPy (8.09x). Close placement: 0.98x overall.
- **Kept:** yes
