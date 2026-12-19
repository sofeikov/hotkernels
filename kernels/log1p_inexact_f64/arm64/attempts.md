# log1p_inexact_f64 attempts (arm64)

All runs on an Apple M1 Pro (performance cores), with `--unlocked` since the kernel is new (`docs/float64-math-design.md`). Clean-room table-free IEEE-754 double-precision `log1p(x)` within 1 ULP of exact `log1p(x)`, no dependency on any C library.

## 1. Baseline: small-range vector fast path + scalar general fallback

- **Idea:** handle `DBL_MIN <= |x| <= 0.25` in 4-lane NEON using `FastTwoSum(2.0, x)` and `log_inexact_f64`'s degree-21 odd polynomial; fall back to scalar `TwoSum(1.0, x) + log(y) + corr` outside `[-0.25, 0.25]`.
- **check:** pass, 35,780 cases (after fixing signed `cmp x10` -> magnitude `cmp x12` against `2^53` in `Ls_general`).
- **run:** `small` (`[-0.25, 0.25]`): 3.29x vs naive C / 3.58x vs NumPy at 1,048,576 (1.38 ms vs 4.93 ms). `random` (`[-0.5, 5.0]`): 0.83x vs naive C / 0.83x vs NumPy at 1,048,576 (6.26 ms vs 5.21 ms) because ~91% of inputs missed the small range.
- **Superseded:** vectorized the general range.

## 2. Vectorized general range (`Lquad_gen`) + exact `FastTwoSum(2.0, f)`

- **Idea:** add a second 4-lane NEON fast path for `x in [-0.999999, -2^-45] U [2^-45, 2^53)` using vectorized Knuth `TwoSum(1.0, x) -> (y, c)`, `corr = c / y`, and vectorized `log(y)` with exact `FastTwoSum(2.0, f)`. Also apply `FastTwoSum(2.0, f)` in `Ls_do_log`.
- **check:** pass, 35,780 cases.
- **run:** 2.38x [2.37 – 2.39] vs naive C overall, 3.20x [3.20 – 3.20] vs NumPy overall. At 1,048,576: `random` 2.80 ms vs 5.04 ms naive C (1.80x) / 5.11 ms NumPy (1.82x); `small` 1.33 ms vs 4.37 ms naive C (3.29x) / 4.74 ms NumPy (3.57x). Close placement: 1.00x.
- **accuracy:** dense `mpmath` (60 dps) over 11,014 samples: max error 0.9993 ULP, 0 > 1 ULP.
- **Kept:** yes
