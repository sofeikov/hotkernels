# pow_inexact_f64 attempts (x86_64)

Uses `vgatherqpd` for the 3 KB L1-resident table (`inv_c`, `log_hi`, `log_lo`), three separate 128-double arrays in `.rodata`.

## 1. 128-entry table-driven `exp2(y * log2(x))` (4-element AVX2+FMA)

- **Idea:** Clean-room 128-entry table-driven `log2(x)` with Sterbenz-exact `u = m - c_i`, double-double `r = u / c_i`, degree-9 `log2(1+r)` polynomial, FMA `TwoProd` `y * (L_hi + L_lo)`, `TwoSum(f0, p_lo)`, and 2-way Horner degree-14 `exp(z)` reconstruction. Scalar fallback matches Linux glibc sNaN rules (`sNaN` in either operand returns `qNaN + FE_INVALID` even for `pow(sNaN, 0)` and `pow(1, sNaN)`). Fixed 64-bit immediate in `test` to `cmp qword ptr [rsp - 32], 0; jns`.
- **check:** pass (102,115 cases)
- **run (Intel Core i5-14600KF, 1,048,576 elements, load 1.67 → 1.38):**
  - `skimage`: 3.51 ms vs 7.01 ms NumPy (**1.99x**), 7.03 ms C (**2.00x**)
  - `astropy`: 3.54 ms vs 7.10 ms NumPy (**2.01x**), 7.23 ms C (**2.05x**)
  - `general`: 3.73 ms vs 7.04 ms NumPy (**1.93x**), 7.25 ms C (**1.97x**)
  - overall: **2.43x** vs NumPy, **2.06x** vs naive C; close placement **0.97x**.
- **Kept:** yes (baseline)

## 2. 2-way `log2` Horner and `FastTwoSum(t1h, t2h)`

- **Idea:** Replace serial 7-deep `c3..c9` Horner with 2-way Horner in `r2` and replace `TwoSum(t1h, t2h)` with `FastTwoSum(t1h, t2h)` (valid since `|t1h| >= |t2h|` on `|r| <= 2^-8`).
- **check:** pass (102,115 cases)
- **run (Intel Core i5-14600KF, 1,048,576 elements, load 2.94 → 1.66):**
  - `skimage`: 3.49 ms vs 7.09 ms NumPy (**2.04x**), 7.14 ms C (**2.05x**); **2.27x** at 16M
  - `astropy`: 3.30 ms vs 7.02 ms NumPy (**2.11x**), 7.12 ms C (**2.13x**); **2.28x** at 16M
  - `general`: 3.32 ms vs 6.99 ms NumPy (**2.07x**), 7.03 ms C (**2.08x**); **2.27x** at 16M
  - overall: **2.53x** vs NumPy, **2.13x** vs naive C; close placement **0.97x**.
- **Kept:** yes
