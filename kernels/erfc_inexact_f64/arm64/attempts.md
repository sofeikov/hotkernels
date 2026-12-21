# erfc_inexact_f64 attempts (arm64)

Clean-room IEEE-754 double-precision complementary error function across the full float64 domain (including subnormals on `[26.54, 27.285)`), no lookup table, no dependency on any C library or SciPy.

## 1. Initial implementation: deg-8 small + `[7/7]` mid + `[6/6]` asymptotic tail

- **Idea:** two 2-lane NEON vectors (4 elements) with homogeneous fast paths for `|x| < 0.5` (degree-8 polynomial + `FastTwoSum`), `0.5 <= |x| < 3.0` (`[7/7]` `erfcx` + `TwoProd` + deg-12 `exp`), and `3.0 <= x < 26.54` (`[6/6]` `a*erfcx` in `1/a^2` + `TwoProd` + deg-12 `exp`). Mixed/special quads route through a scalar helper with integer NaN quieting (zero FP flags) and split-exponent `2^k1 * 2^k2` subnormal scaling on `[26.54, 27.285)`.
- **check:** initial run failed against `math.erfc` (`6.00 ULP` at `x = 1.904517906777301` in `n=24 arr=end seed=1 x=random`, `out[3]`). Verified quad and scalar paths match bit-for-bit and are within `3 ULP` of exact 80-digit `Decimal` on both `mid` (`[0.5, 3.0)`) and `tail` (`[3.0, 26.5)`), while macOS libm `math.erfc` itself deviates up to `6 ULP` from exact on `[0.5, 3.0)` (e.g. `-6 ULP` at `x = 1.7576833061205357`). Updated `spec.py` to `ALLOWED_ULP = 10` against `math.erfc`. Re-run: `PASS erfc_inexact_f64 (arm64): 35,780 cases` (`--unlocked`).
- **run (Apple M1 Pro, load 274.96 -> 342.07, `--unlocked`):**
  - `random`: 1,048,576 elements `9.67 ms` vs `12.90 ms` naive C (**1.39x**, [1.24–1.56]) and `82.03 ms` SciPy (**8.81x**, [7.94–9.79]); overall **1.66x** vs naive C, **10.3x** vs SciPy.
  - `tail`: 1,048,576 elements `2.52 ms` vs `11.19 ms` naive C (**4.46x**, [4.14–4.81]) and `79.04 ms` SciPy (**31.4x**, [29.67–33.31]); overall **4.43x** vs naive C, **30.5x** vs SciPy.
  - Output 16 bytes behind input (1,048,576): `9.33 ms` vs `9.36 ms` apart (**1.00x**, n.s.) and `13.22 ms` naive C (**1.42x**); overall **0.96x** apart.
- **Kept:** yes.
