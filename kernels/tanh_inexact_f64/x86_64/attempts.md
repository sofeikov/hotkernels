# tanh_inexact_f64 attempts (x86_64)

Runs pending on native x86-64 (Intel Core i5-14600KF).

## 1. Initial AVX2+FMA Pade `[5/5]` + deg-13 `exp(2|x|) + 1 - 2/(ex + 1)`

- **Idea:** mirrors ARM64 design with pre-FP integer masking, 4-wide AVX2+FMA region fast paths (`.Lvec4_small_only`, `.Lvec4_med_only`), and `.Lvec4_both` for mixed/special quads.
- **check:** pending native x86-64 run.
- **run:** pending native x86-64 run.
- **Kept:** pending
