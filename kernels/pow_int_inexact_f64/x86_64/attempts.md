# pow_int_inexact_f64 attempts (x86_64)

## 1. Double-double FMA binary exponentiation (8-element 2x4 AVX2+FMA)

- **Idea:** Fast path for `k == 2` (`vmulpd`), general bit-unrolled double-double FMA binary exponentiation for `|k|` in `2..16` with 4-instruction DD reciprocal for `k < 0`, per-`|k|` sign-biased unsigned integer safe-range check `[2^(-floor(800/|k|)), 2^(floor(800/|k|))]`, and normalized-mantissa split-exponent scalar fallback. Loads precede stores so `out` may alias `x` and close-placement stalls are avoided. Fixed 64-bit immediate in `test` to `cmp qword ptr [rsp - 24], 0; jns`.
- **check:** pass (173,270 cases)
- **run (Intel Core i5-14600KF, 1,048,576 elements, load 1.86 → 1.29):**
  - `positive` (`k=3`): 573.1 µs vs 7.06 ms NumPy (**12.3x**), 6.95 ms C (**12.1x**)
  - `positive` (`k=7`): 918.9 µs vs 7.01 ms NumPy (**7.68x**), 6.96 ms C (**7.61x**)
  - `positive` (`k=-3`): 657.3 µs vs 7.05 ms NumPy (**10.3x**), 6.97 ms C (**10.2x**)
  - `signed` (`k=3`): 569.0 µs vs 9.38 ms NumPy (**16.4x**), 9.46 ms C (**16.5x**)
  - `signed` (`k=7`): 907.5 µs vs 9.36 ms NumPy (**10.3x**), 9.42 ms C (**10.3x**)
  - `signed` (`k=-3`): 655.3 µs vs 9.40 ms NumPy (**14.3x**), 9.45 ms C (**14.4x**)
  - overall: **14.4x** vs NumPy, **11.2x** vs naive C; close placement **1.01x**.
- **Kept:** yes
