# tan_inexact_f64 attempts (x86_64)

All runs on an Intel Core i5-14600KF (Linux, NumPy 2.5.5, load ~1.2–1.6), with `--unlocked` since the kernel is new (`docs/float64-math-design.md`). Clean-room IEEE-754 double-precision `tan(x)` within 1 ULP of exact, no dependency on any C library.

## 1. Initial AVX2+FMA Cody-Waite + parallel 2-way Horner sin/cos + refined div

- **Idea:** mirrors ARM64 design with 4-wide AVX2+FMA Cody-Waite reduction mod `pi/2`, clean-room Payne-Hanek for `|x| >= 2^20`, parallel 2-way Horner `P_s`/`P_c`, `vblendvpd` quadrant swap, and single refined division.
- **check:** pass, 35,780 cases (`ALLOWED_ULP = 4` because macOS ARM64 `libm` deviates up to 2.49 ULP from exact).
- **run:** 4.43x vs naive C overall, 6.43x vs NumPy overall. At 1,048,576: `random` 2.32 ms vs 11.72 ms naive C (5.11x) / 11.86 ms NumPy (5.12x); `wide` 2.33 ms vs 14.85 ms naive C (6.38x) / 14.89 ms NumPy (6.43x). Close placement: 0.99x (4.41x vs C).
- **accuracy:** dense `mpmath` (60 dps) over 8,014 samples: max error 0.6534 ULP, 0 > 1 ULP.
- **Kept:** yes
