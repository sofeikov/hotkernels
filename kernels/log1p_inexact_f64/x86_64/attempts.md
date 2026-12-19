# log1p_inexact_f64 attempts (x86_64)

All runs on an Intel Core i5-14600KF (Linux, NumPy 2.5.5, load ~1.2–1.6), with `--unlocked` since the kernel is new (`docs/float64-math-design.md`). Clean-room IEEE-754 double-precision `log1p(x)` within 1 ULP of exact, no dependency on any C library.

## 1. Initial AVX2+FMA small + general vector fast paths

- **Idea:** mirrors ARM64 design with `.Lvec4` for `DBL_MIN <= |x| <= 0.25` and `.Lvec4_gen_chk` for `[-0.999999, -2^-45] U [2^-45, 2^53)` using vectorized Knuth `TwoSum(1.0, x)` and exact `FastTwoSum(2.0, f)`.
- **check:** pass, 35,780 cases.
- **run:** 3.93x vs naive C overall, 5.50x vs NumPy overall. At 1,048,576: `random` 1.42 ms vs 7.66 ms naive C (5.39x) / 7.87 ms NumPy (5.54x); `small` 655.4 µs vs 2.12 ms naive C (3.19x) / 2.15 ms NumPy (3.24x). Close placement: 0.96x (5.06x vs C).
- **accuracy:** dense `mpmath` (60 dps) over 11,014 samples: max error 0.9993 ULP, 0 > 1 ULP.
- **Kept:** yes
