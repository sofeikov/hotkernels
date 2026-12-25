# `cos_inexact_f64` (`x86_64_avx512`)

Target: AMD EPYC 9B45 (Zen 5, `c4d-standard-8`, `threads_per_core=1`). Baseline comparison: `x86_64` (AVX2).

## Attempts

### v1 — 8-lane ZMM, opmask quadrant selection (`vblendmpd`), `zmm16..zmm26` constants (kept)
- Widened 3-term Cody-Waite reduction with Knuth TwoSum and unified degree-17/18 2-way Horner polynomial to 512-bit lanes (`8 f64`/iter vs AVX2's `4 f64`/iter).
- Used `vptestmq` + `vblendmpd` with `{1to8}` broadcasts for quadrant selection.
- Preserved exact 192-bit Payne-Hanek scalar fallback for `|x| >= 2^20` and `inf`/`NaN` flags.
- `judge check cos_inexact_f64 --arch x86_64_avx512 --unlocked`: **PASS** (35,780 cases).
- `judge compare cos_inexact_f64 --arch x86_64_avx512 --against x86_64 --unlocked` (shared VM load `5.38 -> 4.86`):
  - `random`: **1.97x** `[1.95 - 1.99]` (peak **2.04x** at `n=4,096`: `3.0 us` vs `6.1 us`).
  - `solar`: **1.95x** `[1.93 - 1.97]` (peak **2.03x** at `n=256`: `185.9 ns` vs `378.1 ns`).
  - overall: **RESULT: significantly faster (1.958x, 95% interval 1.937 - 1.979)**.
