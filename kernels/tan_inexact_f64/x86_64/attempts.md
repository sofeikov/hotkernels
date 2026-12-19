# tan_inexact_f64 attempts (x86_64)

Runs pending on native x86-64 (Intel Core i5-14600KF).

## 1. Initial AVX2+FMA Cody-Waite + parallel 2-way Horner sin/cos + refined div

- **Idea:** mirrors ARM64 design with 4-wide AVX2+FMA Cody-Waite reduction mod `pi/2`, clean-room Payne-Hanek for `|x| >= 2^20`, parallel 2-way Horner `P_s`/`P_c`, `vblendvpd` quadrant swap, and single refined division.
- **check:** pending native x86-64 run.
- **run:** pending native x86-64 run.
- **Kept:** pending
