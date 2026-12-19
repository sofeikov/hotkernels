# log_inexact_f64 attempts (x86_64)

All runs on an Intel Core i5-14600KF (Linux, NumPy 2.5.5, load ~1.2–1.6), with `--unlocked` since the kernel is new (`docs/float64-math-design.md`). Clean-room IEEE-754 double-precision `log(x)` within 1 ULP of exact, no dependency on any C library.

## 1. Initial AVX2+FMA normalization + exact `FastTwoSum(2.0, f)` + deg-21 poly

- **Idea:** mirrors ARM64 design with 4-wide AVX2+FMA normalization, exact `FastTwoSum(2.0, f)`, 2-way Horner `P(u^2)`, and `FastTwoSum(k * LN2_HI, 2*u)` reconstruction.
- **check:** pass, 35,780 cases.
- **run:** 2.07x vs naive C overall, 2.98x vs NumPy overall. At 1,048,576: `random` 1.09 ms vs 2.20 ms naive C (2.01x) / 2.24 ms NumPy (2.05x); `wide` 1.09 ms vs 2.20 ms naive C (2.03x) / 2.24 ms NumPy (2.75x n.s., wide CI). Close placement: 0.96x (1.90x vs C).
- **accuracy:** dense `mpmath` (60 dps) over 10,009 samples: max error 1.0001 ULP (1 single edge at `x = 50.580303254036394`).
- **Kept:** yes
