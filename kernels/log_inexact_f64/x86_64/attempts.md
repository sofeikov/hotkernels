# log_inexact_f64 attempts (x86_64)

Runs pending on native x86-64 (Intel Core i5-14600KF).

## 1. Initial AVX2+FMA normalization + exact `FastTwoSum(2.0, f)` + deg-21 poly

- **Idea:** mirrors ARM64 design with 4-wide AVX2+FMA normalization, exact `FastTwoSum(2.0, f)`, 2-way Horner `P(u^2)`, and `FastTwoSum(k * LN2_HI, 2*u)` reconstruction.
- **check:** pending native x86-64 run.
- **run:** pending native x86-64 run.
- **Kept:** pending
