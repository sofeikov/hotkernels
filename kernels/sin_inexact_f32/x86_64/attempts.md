# sin_inexact_f32 attempts (x86_64)

All runs on an Intel Core i5-14600KF (Linux x86-64, x86-64-v3 AVX2+FMA), with `--unlocked` since the kernel is new (`docs/float32-math-design.md`). Clean-room IEEE-754 single-precision `sin` within 1 ULP of exact (`<= 2 ULP` vs NumPy), no dependency on any C library.

## 1. Baseline: 8-lane AVX2+FMA 4-term Cody-Waite + Knuth TwoSum + 192-bit Payne-Hanek fallback

- **Idea:** 8-lane AVX2+FMA loop (`.Lvec8`). Fast path (`|x| < 16384.0f`): 4-term exact 10-bit Cody-Waite reduction modulo `pi/2` with one Knuth `TwoSum` and `FastTwoSum` into `(r, rl)`, branchless unified degree-4-in-`r^2` 2-way Horner polynomial selecting sine (`s3..s9`) or cosine (`c4..c10`) by `(q & 1)`, `FastTwoSum(1.0, -0.5*r^2)` for cosine, `rl` compensation, and quadrant sign XOR combined with input sign. Slow path: exact 192-bit Payne-Hanek reduction in `float64` (`.Lsc_ph`) for `|x| >= 16384.0f`, `NaN + FE_INVALID` for `±inf`, quieted NaN for NaN. Fixed four `vblendvps` two-memory-operand errors and one `vsubps` memory-source error so the file assembles cleanly with GNU binutils.
- **check:** pass, 35,780 cases. Dense check vs `float64` reference: max 1 ULP, 97.17% exact, 0 > 1 ULP across 5,000,000 finite elements; NaN/Inf exact.
- **run:** 6.52x [6.46 – 6.58] over naive C overall, 2.06x [1.97 – 2.15] over NumPy. Random at 1,048,576: 655.6 us vs 787.1 us NumPy (1.20x) and 5.68 ms naive C (8.66x); at 16,777,216: 10.99 ms vs 17.42 ms NumPy (1.58x). Solar at 1,048,576: 643.4 us vs 799.7 us NumPy (1.54x) and 7.31 ms naive C (11.26x); at 16,777,216: 10.92 ms vs 17.08 ms NumPy (1.57x). Close placement (out 16 bytes behind in): 0.71x vs apart overall (5.02x vs naive C) — 1,048,576: 693.4 us vs 692.5 us apart (1.00x); 4,194,304: 8.18 ms vs 2.76 ms apart (0.34x, 2.87x vs naive C); 16,777,216: 35.08 ms vs 10.86 ms apart (0.31x, 2.69x vs naive C).
- **Kept:** yes
