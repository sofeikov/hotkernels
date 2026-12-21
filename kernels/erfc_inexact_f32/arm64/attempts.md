# erfc_inexact_f32 attempts (arm64)

Clean-room IEEE-754 single-precision complementary error function (`scipy.special.erfc`) within 2 ULP, no lookup table, no dependency on any C library or SciPy.

## 1. Initial implementation: `f32` deg-4 small + `f64` `[4/5]` tail

- **Idea:** 4-element `f32` fast path for `|x| < 0.5f` (`FastTwoSum` + degree-4 polynomial) and two 2-lane `f64` NEON vectors for `0.5f <= |x| < 10.0541954f` (exact `a*a` in `float64`, `[4/5]` `erfcx`, degree-8 `exp`, exact subnormal rounding on narrowing to `float32`, no slow path). Mixed/special quads route through a scalar helper with integer NaN quieting (zero FP flags).
- **check:** `PASS erfc_inexact_f32 (arm64): 35,780 cases` (`--unlocked`, new spec on PR branch).
- **run (Apple M1 Pro, load 341.65 -> 328.92, `--unlocked`):**
  - `random`: 1,048,576 elements `4.81 ms` vs `13.56 ms` naive C (**2.78x**, [2.65–2.92]) and `12.83 ms` SciPy (**2.63x**, [2.54–2.72]); overall **3.76x** vs naive C, **4.07x** vs SciPy.
  - `tail`: 1,048,576 elements `2.04 ms` vs `14.32 ms` naive C (**7.13x**, [6.89–7.38]) and `11.91 ms` SciPy (**5.87x**, [5.73–6.01]); overall **7.08x** vs naive C, **6.75x** vs SciPy.
  - Output 16 bytes behind input (1,048,576): `4.92 ms` vs `4.86 ms` apart (**0.99x**, n.s.) and `13.52 ms` naive C (**2.75x**).
- **Kept:** yes.
