# log_inexact_f64 attempts (arm64)

All runs on an Apple M1 Pro (performance cores), with `--unlocked` since the kernel is new (`docs/float64-math-design.md`). Clean-room table-free IEEE-754 double-precision `log(x)` within 1 ULP of exact `log(x)`, no dependency on any C library.

## 1. Baseline: 4-lane interleaved NEON normalization + degree-21 odd minimax polynomial

- **Idea:** normalize `x = 2^k * m` with `m in [sqrt(2)/2, sqrt(2)]` using integer bit arithmetic, compute `f = m - 1`, `s = m + 1`, `u = f / s`, evaluate `P(u^2)` with 2-way Horner, reconstruct `k * LN2_HI + (k * LN2_LO + log(m))` via `FastTwoSum`.
- **check:** pass, 35,780 cases.
- **run:** 1.62x vs naive C overall, 2.32x vs NumPy overall (1.72x at 1,048,576 on `random` and `wide`). Close placement: 1.00x.
- **Superseded:** dense `mpmath` (60 dps) found a 1-bit rounding loss in `s = m + 1.0` near `m = 1.2696` (up to 1.34 ULP from exact).

## 2. Exact `FastTwoSum(2.0, f)` for denominator `s = 2 + f`

- **Idea:** replace `s = m + 1.0` with exact `FastTwoSum(2.0, f) -> (s_hi, s_lo)` and fold `-u * s_lo` into `u_lo` in `Lquad`, `Lpair`, and `Lscalar`.
- **check:** pass, 35,780 cases.
- **run:** 1.46x [1.46 – 1.46] vs naive C overall, 2.08x [2.08 – 2.08] vs NumPy overall. At 1,048,576: 2.01 ms vs 2.93 ms naive C (1.45x) / 3.09 ms NumPy (1.54x) on `random`; 1.99 ms vs 2.88 ms naive C (1.45x) / 3.04 ms NumPy (1.54x) on `wide`. Close placement: 1.00x.
- **accuracy:** dense `mpmath` (60 dps) over 10,009 samples: max error 1.0001 ULP (single 1-integer-ULP rounding edge at `x = 50.580303254036394`).
- **Kept:** yes
