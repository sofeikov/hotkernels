# log_inexact_f32 attempts (x86_64)

All runs on an Intel Core i5-14600KF (Linux x86-64, x86-64-v3 AVX2+FMA), with `--unlocked` since the kernel is new (`docs/float32-math-design.md`). Clean-room IEEE-754 single-precision `log` within 1 ULP of exact (`<= 4 ULP` vs NumPy), no dependency on any C library.

## 1. Baseline: 16-element AVX2+FMA load-ahead centered degree-10 2-way Horner

- **Idea:** two interleaved 8-lane AVX2+FMA vectors (`.Lvec16`, loading both before storing). Fast path for positive normals (`0x00800000 <= bits < 0x7f800000`): subtract `OFF = 0x3f3504f3` (`sqrt(2)/2`), extract exponent `k` and mantissa `m` in `[sqrt(2)/2, sqrt(2)]`, evaluate degree-10 minimax polynomial in `f = m - 1` via 2-way Horner, add `k * LN2`. Zero lookup tables and zero divisions. Slow path handles subnormals, `±0`, negatives, `+inf`, and NaNs.
- **check:** pass, 35,780 cases. Dense check vs `float64` reference: max 1 ULP, 95.74% exact, 0 > 1 ULP across 4,000,000 finite elements; NaN/Inf exact.
- **run:** 7.91x [7.71 – 8.12] over naive C overall, 6.35x [6.05 – 6.67] over NumPy. Random at 1,048,576: 217.7 us vs 915.4 us NumPy (4.23x) and 1.84 ms naive C (8.48x); at 16,777,216: 6.74 ms vs 19.29 ms NumPy (2.81x). Wide at 1,048,576: 215.1 us vs 925.9 us NumPy (4.26x) and 1.83 ms naive C (8.42x); at 16,777,216: 6.22 ms vs 19.42 ms NumPy (3.02x). Close placement (out 16 bytes behind in): 0.83x vs apart overall (6.55x vs naive C) — 1,048,576: 232.2 us vs 236.7 us apart (1.02x); 4,194,304: 3.16 ms vs 1.67 ms apart (0.53x, 3.49x vs naive C); 16,777,216: 13.14 ms vs 6.64 ms apart (0.51x, 3.45x vs naive C).
- **Kept:** yes
