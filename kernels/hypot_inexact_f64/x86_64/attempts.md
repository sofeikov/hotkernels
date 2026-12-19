# hypot_inexact_f64 attempts (x86_64)

Runs pending on native x86-64 (Intel Core i5-14600KF).

## 1. Initial AVX2+FMA zero-division `TwoProd` + `FastTwoSum` + `vsqrtpd`

- **Idea:** mirrors ARM64 design with branchless `u >= v` ordering, `TwoProd` + `FastTwoSum` + `vsqrtpd`, scalar fallback checking `sNaN` before `±inf`, and scaling for huge/tiny values.
- **check:** pending native x86-64 run.
- **run:** pending native x86-64 run.
- **Kept:** pending
