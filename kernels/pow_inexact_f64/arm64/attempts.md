# pow_inexact_f64 attempts (arm64)

## 1. 128-entry table-driven `exp2(y * log2(x))` (2-element NEON `Lpair`)

- **Idea:** Clean-room 128-entry read-only table for `log2(x)` with Sterbenz-exact `u = m - c_i`, double-double `r = u / c_i`, degree-9 `log2(1+r)` polynomial, FMA `TwoProd` `y * (L_hi + L_lo)`, `TwoSum(f0, p_lo)`, and 2-way Horner degree-14 `exp(z)` reconstruction. Scalar fallback matches macOS libm sNaN rules (`pow(sNaN, 0) == 1`, `pow(1, sNaN) == 1`).
- **check:** pass (102,115 cases)
- **run (Apple M1 Pro, 1,048,576 elements, load 44.66 → 42.83):**
  - `skimage`: 7.30 ms vs 8.19 ms NumPy (**1.13x**), 8.40 ms C (**1.16x**)
  - `astropy`: 7.28 ms vs 10.64 ms NumPy (**1.46x**), 10.73 ms C (**1.47x**)
  - `general`: 7.25 ms vs 12.26 ms NumPy (**1.69x**), 12.02 ms C (**1.66x**)
  - overall: **1.64x** vs NumPy, **1.35x** vs naive C; close placement **1.00x**.
- **Kept:** yes (baseline)

## 2. Unroll to 4-element `Lquad`, NEON decomposition, 2-way `log2` Horner, `FastTwoSum(t1h, t2h)`

- **Idea:** Saturate M1 Pro's 4 NEON pipes by running two independent 2-lane vectors (`Lquad`), move domain checks and `e`/`m`/`c`/`idx` decomposition into NEON, replace serial 7-deep `c3..c9` Horner with 2-way Horner in `r2`, and replace `TwoSum(t1h, t2h)` with `FastTwoSum(t1h, t2h)` (`|t1h| >= |t2h|` everywhere on `|r| <= 2^-8`). Use `x8` for the `Lquad_slow` loop counter because `Lscalar` clobbers `x13`.
- **check:** pass (102,115 cases)
- **run (Apple M1 Pro, 1,048,576 elements, load 57.34 → 50.36):**
  - `skimage`: 6.69 ms vs 8.09 ms NumPy (**1.21x**), 8.29 ms C (**1.26x**)
  - `astropy`: 6.58 ms vs 10.53 ms NumPy (**1.60x**), 10.53 ms C (**1.60x**)
  - `general`: 6.61 ms vs 12.05 ms NumPy (**1.84x**), 11.94 ms C (**1.80x**)
  - overall: **1.79x** vs NumPy, **1.48x** vs naive C; close placement **1.00x**.
- **Kept:** yes
