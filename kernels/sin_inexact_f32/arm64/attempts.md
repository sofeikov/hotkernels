# sin_inexact_f32 attempts (arm64)

All runs on an Apple M1 Pro (performance cores), with `--unlocked` since the kernel is new (`docs/float32-math-design.md`). Clean-room IEEE-754 single-precision `sin` within 1 ULP of exact (`<= 2 ULP` vs NumPy), no dependency on any C library.

## 1. Baseline: 2-vector NEON 4-term Cody-Waite + Knuth TwoSum + 192-bit Payne-Hanek fallback

- **Idea:** two independent 4-lane NEON vectors (8 elements) per iteration. Fast path (`|x| < 16384.0f`): 4-term exact 10-bit Cody-Waite reduction modulo `pi/2` with one Knuth `TwoSum` and `FastTwoSum` into `(r, rl)`, branchless unified degree-4-in-`r^2` 2-way Horner polynomial selecting sine (`s3..s9`) or cosine (`c4..c10`) by `(q & 1)`, `FastTwoSum(1.0, -0.5*r^2)` for cosine, `rl` compensation, and quadrant sign XOR combined with input sign. Slow path: exact 192-bit Payne-Hanek reduction in `float64` for `|x| >= 16384.0f`, `NaN + FE_INVALID` for `±inf`, quieted NaN for NaN.
- **check:** pass, 35,780 cases. Dense check vs `float64` reference: max 1 ULP, 98.57% exact, 0 > 1 ULP.
- **run:** 3.21x [3.19 – 3.23] over naive C overall, 2.66x [2.65 – 2.67] over NumPy. Random at 1,048,576: 1.11 ms vs 2.07 ms NumPy (1.85x) and 7.60 ms naive C (6.78x); at 16,777,216: 17.82 ms vs 32.72 ms NumPy (1.83x). Solar at 1,048,576: 1.11 ms vs 2.03 ms NumPy (1.83x) and 2.73 ms naive C (2.46x); at 16,777,216: 17.97 ms vs 32.74 ms NumPy (1.82x). Close placement: 1.00x.
- **Kept:** yes
