# `sin_inexact_f64` (`x86_64_avx512`)

Target: AMD EPYC 9B45 (Zen 5, `c4d-standard-8`, `threads_per_core=1`). Baseline comparison: `x86_64` (AVX2).

## Attempts

### v1 — 8-lane ZMM, opmask quadrant selection (`vblendmpd`), `zmm16..zmm26` constants (kept)
- Widened 3-term Cody-Waite reduction with Knuth TwoSum and unified degree-17/18 2-way Horner polynomial to 512-bit lanes (`8 f64`/iter vs AVX2's `4 f64`/iter).
- Used `vptestmq` + `vblendmpd` with `{1to8}` broadcasts for quadrant selection, and zero-masked `vmovdqa64 zmm10{k4}{z}, zmm0` for exact `-0.0` preservation.
- Preserved exact 192-bit Payne-Hanek scalar fallback for `|x| >= 2^20`, subnormal `FE_UNDERFLOW`, and `inf`/`NaN` flags.
- `judge check sin_inexact_f64 --arch x86_64_avx512 --unlocked`: **PASS** (35,780 cases).
- `judge compare sin_inexact_f64 --arch x86_64_avx512 --against x86_64 --unlocked` (shared VM load `7.85 -> 6.62`, ref loop drift `3.8%`):
  - `random`: **1.98x** `[1.97 - 1.98]` (peak **2.02x** at `n=256, 4,096`).
  - `solar`: **1.96x** `[1.93 - 1.98]` (peak **2.02x** at `n=256`).
  - overall: **RESULT: significantly faster (1.965x, 95% interval 1.954 - 1.977)**.
