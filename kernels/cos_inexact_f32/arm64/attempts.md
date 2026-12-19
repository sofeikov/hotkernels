# cos_inexact_f32 attempts (arm64)

All runs on an Apple M1 Pro (performance cores), with `--unlocked` since the kernel is new (`docs/float32-math-design.md`). Clean-room IEEE-754 single-precision `cos` within 1 ULP of exact (`<= 2 ULP` vs NumPy), no dependency on any C library.

## 1. Baseline: 2-vector NEON 4-term Cody-Waite + Knuth TwoSum + 192-bit Payne-Hanek fallback

- **Idea:** two independent 4-lane NEON vectors (8 elements) per iteration. Fast path (`|x| < 16384.0f`): 4-term exact 10-bit Cody-Waite reduction modulo `pi/2` (`0x3fc90000`, `0x39fd8000`, `0x34a88000`, `0x2e85a309`) with one Knuth `TwoSum` and `FastTwoSum` into `(r, rl)`, then a branchless unified degree-4-in-`r^2` 2-way Horner polynomial selecting sine (`s3..s9`) or cosine (`c4..c10`) by `(q & 1)`, `FastTwoSum(1.0, -0.5*r^2)` for cosine, `rl` compensation, and quadrant sign XOR. Slow path: exact 192-bit Payne-Hanek reduction in `float64` for `|x| >= 16384.0f` (up to `FLT_MAX`), `NaN + FE_INVALID` for `±inf`, quieted NaN for NaN.
- **check:** pass, 35,780 cases. Dense check vs `float64` reference: max 1 ULP, 98.57% exact, 0 > 1 ULP.
- **run:** 5.31x [5.14 – 5.48] over naive C overall, 2.75x [2.74 – 2.76] over NumPy. Random at 1,048,576: 1.08 ms vs 2.06 ms NumPy (1.91x) and 8.15 ms naive C (7.54x); at 16,777,216: 17.46 ms vs 33.10 ms NumPy (1.89x). Solar at 1,048,576: 1.08 ms vs 2.05 ms NumPy (1.89x) and 8.47 ms naive C (7.82x); at 16,777,216: 17.37 ms vs 32.83 ms NumPy (1.89x). Close placement: 1.00x.
- **Kept:** yes
