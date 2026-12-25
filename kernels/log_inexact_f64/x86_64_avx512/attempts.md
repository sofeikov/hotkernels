# `log_inexact_f64` (`x86_64_avx512`)

Target: AMD EPYC 9B45 (Zen 5, `c4d-standard-8`, `threads_per_core=1`). Baseline comparison: `x86_64` (AVX2).

## Attempts

### v1 — 2x-unrolled ZMM (16 `f64`/iter), `vcvtqq2pd`, unsigned range check (kept)
- Widened table-free `[sqrt(2)/2, sqrt(2)]` normalization and degree-21 odd minimax polynomial to 512-bit lanes, unrolled 2x (16 `f64`/iter vs AVX2's 4 `f64`/iter), overlapping two independent `vdivpd` instructions.
- Used `vcvtqq2pd` (AVX-512DQ) for direct `int64 -> double` exponent conversion (replacing AVX2's `vextracti128 + vshufps + vcvtdq2pd`).
- Simplified positive-normal check to 2 instructions: `vpsubq (x - DBL_MIN)` + `vpcmpuq >= (INF - DBL_MIN)`.
- Held 16 hot constants in `zmm16..zmm31` with `{1to8}` embedded broadcasts for `c6..c9`.
- `judge check log_inexact_f64 --arch x86_64_avx512 --unlocked`: **PASS** (35,780 cases).
- `judge compare log_inexact_f64 --arch x86_64_avx512 --against x86_64 --unlocked` (shared VM load `8.92 -> 7.81`, ref loop drift `4.5%`):
  - `random`: **2.33x** `[2.26 - 2.40]` (peak **2.48x** at `n=1,024..4,096`: `616.8 ns` vs `1.5 us`).
  - `wide`: **2.30x** `[2.17 - 2.44]` (peak **2.48x** at `n=256..1,024`: `615.7 ns` vs `1.5 us`).
  - overall: **RESULT: significantly faster (2.317x, 95% interval 2.224 - 2.414)**.
