# pow_int_inexact_f64 attempts (arm64)

## 1. Double-double FMA binary exponentiation (4-element 2x2 NEON)

- **Idea:** Fast path for `k == 2` (`fmul`), general bit-unrolled double-double FMA binary exponentiation for `|k|` in `2..16` with 4-instruction DD reciprocal for `k < 0`, per-`|k|` integer safe-range check `[2^(-floor(800/|k|)), 2^(floor(800/|k|))]`, and normalized-mantissa split-exponent scalar fallback. Loads precede stores so `out` may alias `x`.
- **check:** pass (173,270 cases)
- **run (Apple M1 Pro, 1,048,576 elements, load 78.81 → 52.62):**
  - `positive` (`k=3`): 1.31 ms vs 7.98 ms NumPy (**6.13x**), 8.17 ms C (**6.28x**)
  - `positive` (`k=7`): 2.18 ms vs 8.13 ms NumPy (**3.74x**), 8.27 ms C (**3.82x**)
  - `positive` (`k=-3`): 1.51 ms vs 8.99 ms NumPy (**5.96x**), 8.98 ms C (**5.96x**)
  - `signed` (`k=3`): 1.31 ms vs 11.75 ms NumPy (**8.90x**), 11.74 ms C (**8.92x**)
  - `signed` (`k=7`): 2.19 ms vs 11.62 ms NumPy (**5.35x**), 11.94 ms C (**5.44x**)
  - `signed` (`k=-3`): 1.54 ms vs 12.60 ms NumPy (**8.20x**), 12.81 ms C (**8.29x**)
  - overall: **7.57x** vs NumPy, **5.98x** vs naive C; close placement **1.00x**.
- **Kept:** yes
