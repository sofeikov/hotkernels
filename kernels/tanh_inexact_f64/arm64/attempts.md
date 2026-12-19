# tanh_inexact_f64 attempts (arm64)

All runs on an Apple M1 Pro (performance cores), with `--unlocked` since the kernel is new (`docs/float64-math-design.md`). Clean-room table-free IEEE-754 double-precision `tanh(x)` within 1 ULP of exact, with pre-FP integer masking so `sNaN` and subnormals raise zero flags (matching NumPy on both ARM64 macOS and x86-64 Linux).

## 1. Baseline: 2-lane NEON deg-21 small poly + deg-14 exp with refined division

- **Idea:** switch at `|x| = 0.25`. Small range uses degree-21 odd minimax polynomial; medium range uses degree-14 `exp(2|x|)` with Cody-Waite `r_lo`, `FastTwoSum(ex, ±1)`, and one refined division.
- **check:** pass, 35,780 cases (after fixing `fnmsub` -> `fmsub` in `Ltail` and upgrading from deg-12 `1 - 2/(ex+1)`).
- **run:** 1.32x vs naive C overall, 0.93x vs NumPy overall (0.70x at 1,048,576 on both `random` and `small`). Close placement: 1.00x.
- **Superseded:** adding region dispatch and 4-lane interleaving.

## 2. 4-lane interleaved `Lquad` with region fast paths (`Lquad_small`, `Lquad_med`)

- **Idea:** add `Lquad_small` and `Lquad_med` fast paths when all 4 lanes fall in one region, skipping the unused branch.
- **check:** pass, 35,780 cases.
- **run:** 3.15x vs naive C overall, 2.25x vs NumPy overall. At 1,048,576: `small` 1.07 ms vs 3.39 ms NumPy (3.17x); `random` 4.03 ms vs 3.46 ms NumPy (0.86x).
- **Superseded:** raising switch to `0.75` eliminates cancellation in `1 - 2/(ex+1)`.

## 3. Pade `[5/5]` rational on `[0, 0.75)` + simple `deg-13 exp(2|x|) + 1 - 2/(ex + 1)`

- **Idea:** replace the degree-21 small polynomial with a Pade `[5/5]` rational `a + a^3 * P5(a^2)/Q5(a^2)` on `[2^-28, 0.75)`. On `[0.75, 19.061547465398498)`, `exp(2|x|) >= 4.48`, so `1 - 2/(exp(2|x|) + 1)` needs no `rl`, no `FastTwoSum(ex, ±1)`, and no refined division. Keep 4-lane interleaved `Lquad_med`, `Lquad_small`, and `Lquad_both`.
- **check:** pass, 35,780 cases.
- **run:** 3.01x [2.98 – 3.05] vs naive C overall, 2.49x [2.48 – 2.49] vs NumPy overall. At 1,048,576: `small` (`[-0.75, 0.75]`) 1.17 ms vs 5.56 ms naive C (4.78x) / 3.48 ms NumPy (2.96x); `random` (`[-5, 5]`) 3.73 ms vs 7.89 ms naive C (2.13x) / 3.39 ms NumPy (0.91x; 1.54x overall, 1.33x at 16,384). Close placement: 1.00x.
- **accuracy:** dense `mpmath` (60 dps) over 32,010 samples: max error 1.0012 ULP (single 1-integer-ULP edge at `x = 0.7660666745946403`).
- **Kept:** yes
