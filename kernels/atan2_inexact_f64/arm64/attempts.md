# atan2_inexact_f64 attempts (arm64)

All runs on an Apple M1 Pro (performance cores), with `--unlocked` since the kernel is new (`docs/atan2-design.md`). Clean-room IEEE-754 double-precision `atan2` within 1 ULP of NumPy, no lookup table, no dependency on any C library's algorithm or constants.

## 1. Baseline: clean-room 2-vector NEON minimax polynomial

- **Idea:** two independent 2-lane NEON vectors (4 elements) per iteration, interleaved. Integer bit comparison selects `u = max(|x|, |y|)` and `v = min(|x|, |y|)` so NaNs always land in `u`; any lane with `u` outside `[2^-500, 2^500)` or `v != 0 && exp(u) - exp(v) >= 240` routes the 4-element group to a clean-room scalar fallback before any floating-point operation executes. On the fast path, reduce `v > u * tan(pi/8)` via `r = (v - u) / (v + u)`, compute `inv_den = 1.0 / den` (one `fdiv` per vector) plus one FMA residual `r_lo`, evaluate a degree-10 minimax polynomial `P(r^2)` (11 constants, 2-way Horner, 0.045 ULP max error), combine with `q * pi/4` split into `PI4_HI + PI4_LO`, and restore `y`'s sign bit.
- **check:** pass, 88,797 cases.
- **compare:** n/a (first version). `run`: 5.32x [5.29 – 5.33] over naive C overall, 7.34x [7.31 – 7.35] over NumPy. Random at 1,048,576: 2.97 ms vs 26.83 ms NumPy (9.03x). Gradients at 1,048,576: 5.18 ms vs 21.18 ms NumPy (4.09x). Close placement: 1.00x.
- **Kept:** yes
- **Notes:** in `gradients`, 4% of pairs are `(0, 0)`, which hit `u < 2^-500` and sent the whole 4-element group to the scalar fallback.

## 2. Keep `(0, 0)` on the vector path

- **Idea:** mask `out_of_range` by `u != 0` (`cmtst` + `and`) and substitute `den = 1.0` where `u == 0` (`cmeq` + `bit`), so `(±0, ±0)` stays on the vector path with `num = 0`, `r = 0`, and exact `±0.0` / `±pi`, eliminating scalar fallbacks and branch mispredictions on flat image gradients.
- **check:** pass, 88,797 cases.
- **compare:** `run`: 5.78x [5.75 – 5.80] over naive C overall, 8.07x [8.04 – 8.10] over NumPy. Gradients at 1,048,576 jumped from 5.18 ms (4.09x) to 3.24 ms (6.62x vs NumPy; 7.21x overall). Random at 1,048,576: 3.21 ms vs 27.06 ms NumPy (8.42x; 9.03x overall). Close placement: 1.00x.
- **Kept:** yes
- **Notes:** 20M-pair check against macOS `libm` confirmed 0 elements > 1 ULP, 0 special-value mismatches, and 0 reported-flag mismatches.
