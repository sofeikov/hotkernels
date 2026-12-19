# hypot_inexact_f64 attempts (x86_64)

All runs on an Intel Core i5-14600KF (Linux, NumPy 2.5.5, load ~1.2–1.6), with `--unlocked` since the kernel is new (`docs/float64-math-design.md`). Clean-room IEEE-754 double-precision `hypot(x, y)` within 1 ULP of exact, no dependency on any C library.

## 1. Initial AVX2+FMA zero-division `TwoProd` + `FastTwoSum` + `vsqrtpd`

- **Idea:** mirrors ARM64 design with branchless `u >= v` ordering, `TwoProd` + `FastTwoSum` + `vsqrtpd`, scalar fallback checking `sNaN` before `±inf`, and scaling for huge/tiny values.
- **check:** pass, 97,946 cases (after attempt 2).
- **run:** 9.84x vs naive C overall, 13.9x vs NumPy overall. At 1,048,576: `random` 790.9 µs vs 7.74 ms naive C (9.87x) / 7.60 ms NumPy (9.55x); `gradients` 800.3 µs vs 8.89 ms naive C (11.3x) / 9.17 ms NumPy (11.5x). Close placement: 0.99x (9.45x vs C).
- **accuracy:** dense `mpmath` (60 dps) over 7,007 samples: max error 0.8231 ULP, 0 > 1 ULP.
- **Kept:** yes

## 2. Refine scalar fallback `sqrt` for exact `DBL_MAX` overflow rounding (`e69b6f1a`)

- **Idea:** `x = 2.285271003868904e+300, y = DBL_MAX` has exact `hypot = DBL_MAX + 0.728 ULP` (overflows to `+inf`). An unrefined scalar `sqrt(s + s_lo)` rounded down to `DBL_MAX`; added a 1-step compensation refinement on the scalar fallback path only.
- **check:** pass, 97,946 cases.
- **run:** scalar fallback only; vector fast path unchanged.
- **Kept:** yes (domain/correctness fix).
