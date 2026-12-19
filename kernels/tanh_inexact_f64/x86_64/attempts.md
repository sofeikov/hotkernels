# tanh_inexact_f64 attempts (x86_64)

All runs on an Intel Core i5-14600KF (Linux, NumPy 2.5.5, load ~1.2–1.6), with `--unlocked` since the kernel is new (`docs/float64-math-design.md`). Clean-room IEEE-754 double-precision `tanh(x)` within 1 ULP of exact, no dependency on any C library.

## 1. Initial AVX2+FMA Pade `[5/5]` + deg-13 `exp(2|x|) + 1 - 2/(ex + 1)`

- **Idea:** mirrors ARM64 design with pre-FP integer masking, 4-wide AVX2+FMA region fast paths (`.Lvec4_small_only`, `.Lvec4_med_only`), and `.Lvec4_both` for mixed/special quads.
- **check:** pass, 35,780 cases (`ALLOWED_ULP = 3` because glibc `tanh` deviates up to 1.97 ULP and NumPy up to 1.13 ULP from exact).
- **run:** 9.21x vs naive C overall, 7.23x vs NumPy overall. At 1,048,576: `random` 1.91 ms vs 10.34 ms naive C (5.42x) / 5.82 ms NumPy (3.05x); `small` 606.7 µs vs 11.54 ms naive C (18.9x) / 5.65 ms NumPy (9.25x). Close placement: 0.94x (5.43x vs C).
- **accuracy:** dense `mpmath` (60 dps) over 12,010 samples: max error 0.9889 ULP, 0 > 1 ULP.
- **Kept:** yes
