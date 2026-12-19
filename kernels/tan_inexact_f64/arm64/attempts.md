# tan_inexact_f64 attempts (arm64)

All runs on an Apple M1 Pro (performance cores), with `--unlocked` since the kernel is new (`docs/float64-math-design.md`). Clean-room IEEE-754 double-precision `tan(x)` within 0.66 ULP of exact `tan(x)` (4 ULP tolerance against NumPy because macOS ARM64 `libm` `tan` deviates up to 2.49 ULP from exact, e.g., at `x = 8.112647694052688`).

## 1. Baseline: 2-lane NEON Cody-Waite + parallel sin/cos + refined division

- **Idea:** 3-piece Cody-Waite reduction mod `pi/2` (Knuth `TwoSum` + `PI2_3`) for `2^-200 <= |x| < 2^20`, clean-room Payne-Hanek for `|x| >= 2^20`, parallel degree-15/16 `sin`/`cos` polynomials with `(hi, lo)` tails, quadrant swap, single refined division.
- **check:** pass, 35,780 cases (with `ALLOWED_ULP = 4`).
- **run:** 1.04x vs naive C overall, 1.35x vs NumPy overall. At 1,048,576: `random` 5.01 ms vs 6.27 ms NumPy (1.25x); `wide` 5.01 ms vs 4.70 ms NumPy (0.94x). Close placement: 1.00x.
- **Superseded:** 4-lane interleaving and 2-way Horner.

## 2. 4-lane interleaved `Lquad` + 2-way Horner for `P_s` and `P_c`

- **Idea:** process 4 elements (two independent 2-lane NEON vectors) per iteration through Cody-Waite, 2-way Horner `P_s`/`P_c` (`rr2 = rr * rr`), `(s, c)` tails, and back-to-back `fdiv`s to hide latency.
- **check:** pass, 35,780 cases.
- **run:** 1.15x [1.14 – 1.15] vs naive C overall, 1.48x [1.48 – 1.48] vs NumPy overall. At 1,048,576: `random` 4.55 ms vs 6.20 ms naive C (1.37x) / 6.18 ms NumPy (1.36x); `wide` 4.51 ms vs 4.77 ms naive C (1.06x) / 4.64 ms NumPy (1.03x). Close placement: 1.00x.
- **accuracy:** dense `mpmath` (60 dps) over 8,014 samples: max error 0.6247 ULP, 0 > 1 ULP.
- **Kept:** yes
