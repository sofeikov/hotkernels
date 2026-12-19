# cos_inexact_f32 attempts (x86_64)

All runs on an Intel Core i5-14600KF (Linux x86-64, x86-64-v3 AVX2+FMA), with `--unlocked` since the kernel is new (`docs/float32-math-design.md`). Clean-room IEEE-754 single-precision `cos` within 1 ULP of exact (`<= 2 ULP` vs NumPy), no dependency on any C library.

## 1. Baseline: 8-lane AVX2+FMA 4-term Cody-Waite + Knuth TwoSum + 192-bit Payne-Hanek fallback

- **Idea:** 8-lane AVX2+FMA loop (`.Lvec8`). Fast path (`|x| < 16384.0f`): 4-term exact 10-bit Cody-Waite reduction modulo `pi/2` with one Knuth `TwoSum` and `FastTwoSum` into `(r, rl)`, branchless unified degree-4-in-`r^2` 2-way Horner polynomial selecting sine (`s3..s9`) or cosine (`c4..c10`) by `(q & 1)`, `FastTwoSum(1.0, -0.5*r^2)` for cosine, `rl` compensation, and quadrant sign XOR. Slow path: exact 192-bit Payne-Hanek reduction in `float64` (`.Lsc_ph`) for `|x| >= 16384.0f`, `NaN + FE_INVALID` for `±inf`, quieted NaN for NaN. Fixed four `vblendvps` two-memory-operand errors and one `vsubps` memory-source error so the file assembles cleanly with GNU binutils.
- **check:** pass, 35,780 cases. Dense check vs `float64` reference: max 1 ULP, 97.18% exact, 0 > 1 ULP across 5,000,000 finite elements; NaN/Inf exact.
- **run:** 6.95x [6.89 – 7.00] over naive C overall, 2.13x [2.08 – 2.19] over NumPy. Random at 1,048,576: 651.4 us vs 811.2 us NumPy (1.26x) and 5.85 ms naive C (9.01x); at 16,777,216: 10.88 ms vs 17.41 ms NumPy (1.60x). Solar at 1,048,576: 645.0 us vs 812.8 us NumPy (1.26x) and 7.37 ms naive C (11.40x); at 16,777,216: 10.80 ms vs 17.28 ms NumPy (1.60x). Close placement (out 16 bytes behind in): 0.70x vs apart overall (5.39x vs naive C) — 1,048,576: 691.3 us vs 679.6 us apart (0.98x); 4,194,304: 8.14 ms vs 2.72 ms apart (0.33x, 2.94x vs naive C); 16,777,216: 34.92 ms vs 10.89 ms apart (0.31x, 2.75x vs naive C).
- **Kept:** yes
