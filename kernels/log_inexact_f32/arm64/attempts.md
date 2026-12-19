# log_inexact_f32 attempts (arm64)

All runs on an Apple M1 Pro (performance cores), with `--unlocked` since the kernel is new (`docs/float32-math-design.md`). Clean-room IEEE-754 single-precision `log` within 1 ULP of exact (`<= 4 ULP` vs NumPy), no dependency on any C library.

## 1. Baseline: 2-vector NEON centered degree-10 2-way Horner (no table, no division)

- **Idea:** two independent 4-lane NEON vectors (8 elements) per iteration. Fast path for positive normals (`0x00800000 <= bits < 0x7f800000`): subtract `OFF = 0x3f3504f3` (`sqrt(2)/2`) to extract unbiased exponent `k` and mantissa `m` in `[sqrt(2)/2, sqrt(2)]`, then evaluate a degree-10 polynomial in `f = m - 1` via 2-way Horner and add `k * LN2`. Zero lookup tables and zero divisions. Slow path handles subnormals (normalize via `x * 2^25`), `±0` (`-inf + FE_DIVBYZERO`), negative inputs (`NaN + FE_INVALID`), `+inf`, and NaNs.
- **check:** pass, 35,780 cases. Dense check vs `float64` reference: max 1 ULP, 99.44% exact, 0 > 1 ULP.
- **run:** 4.61x [4.59 – 4.62] over naive C overall, 7.00x [6.97 – 7.03] over NumPy. Random at 1,048,576: 467.4 us vs 2.35 ms NumPy (5.06x) and 2.18 ms naive C (4.67x); at 16,777,216: 7.62 ms vs 38.27 ms NumPy (5.01x). Wide at 1,048,576: 474.2 us vs 2.40 ms NumPy (5.08x) and 2.21 ms naive C (4.67x); at 16,777,216: 7.45 ms vs 37.68 ms NumPy (5.04x). Close placement: 1.00x.
- **Kept:** yes
