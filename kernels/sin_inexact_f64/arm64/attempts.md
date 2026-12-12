# sin_inexact_f64 attempts (arm64)

All runs on an Apple M1 Pro (performance cores), with `--unlocked` since the kernel is new (`docs/lazy-inexact-design.md`). Clean-room IEEE-754 double-precision `sin` within 1 ULP of NumPy, no dependency on any C library.

## 1. Baseline: 2-vector NEON 3-term Cody-Waite + Knuth TwoSum + 192-bit Payne-Hanek fallback

- **Idea:** two independent 2-lane NEON vectors (4 elements) per iteration. Fast path for `|x| == 0 || 2^-200 <= |x| < 2^20`: 3-term Cody-Waite reduction mod `pi/2` with Knuth TwoSum compensation into `(rh, rl)`, degree-17 sine and degree-18 cosine Taylor polynomials (2-way Horner in `r^2`) with TwoProd on `r^2` and `r^3` and FastTwoSum on `1 - 0.5*r^2`, branchless quadrant select (`q = k_magic & 3`), and `-0.0` sign preservation folded into the quadrant sign mask with zero extra registers. Scalar fallback uses 192-bit Payne-Hanek for `|x| >= 2^20`, exact `x` with `FE_UNDERFLOW` for nonzero subnormals, exact `x` with no flags for tiny normals and `±0.0`, `NaN + FE_INVALID` for `±inf`, and quieted NaN for NaNs.
- **check:** pass, 35,780 cases.
- **compare:** n/a (first version). `run`: 1.87x [1.79 – 1.95] over naive C overall, 2.74x [2.74 – 2.75] over NumPy. Random at 1,048,576: 3.54 ms vs 8.31 ms NumPy (2.35x); at 16,777,216: 56.62 ms vs 132.36 ms NumPy (2.34x). Solar at 1,048,576: 3.53 ms vs 8.41 ms NumPy (2.39x); at 16,777,216: 56.70 ms vs 134.31 ms NumPy (2.37x). Close placement: 1.00x.
- **Kept:** yes

## 2. Branchless unified single-polynomial fast path

- **Idea:** same unified single-polynomial refactor as `cos_inexact_f64` (drop TwoProd on `r^2`/`r^3`, keep Knuth TwoSum + FastTwoSum Cody-Waite, blend `(s_i, c_i)` by `q & 1`, keep `-0.0` sign folded into `neg_mask`).
- **check:** pass, 35,780 cases.
- **compare:** `run`: 2.54x [2.51 – 2.56] over naive C overall, 3.77x [3.76 – 3.77] over NumPy (up from 2.74x). Random at 1,048,576: 2.60 ms vs 8.42 ms NumPy (3.23x); at 16,777,216: 41.37 ms vs 132.76 ms NumPy (3.21x). Solar at 1,048,576: 2.56 ms vs 8.37 ms NumPy (3.27x); at 16,777,216: 41.40 ms vs 134.74 ms NumPy (3.25x). Close placement: 1.00x.
- **Kept:** yes
