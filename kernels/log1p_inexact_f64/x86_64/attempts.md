# log1p_inexact_f64 attempts (x86_64)

Runs pending on native x86-64 (Intel Core i5-14600KF).

## 1. Initial AVX2+FMA small + general vector fast paths

- **Idea:** mirrors ARM64 design with `.Lvec4` for `DBL_MIN <= |x| <= 0.25` and `.Lvec4_gen_chk` for `[-0.999999, -2^-45] U [2^-45, 2^53)` using vectorized Knuth `TwoSum(1.0, x)` and exact `FastTwoSum(2.0, f)`.
- **check:** pending native x86-64 run.
- **run:** pending native x86-64 run.
- **Kept:** pending
