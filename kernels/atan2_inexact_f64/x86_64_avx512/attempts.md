# `atan2_inexact_f64` (`x86_64_avx512`)

Target: AMD EPYC 9B45 (Zen 5, `c4d-standard-8`, `threads_per_core=1`). Baseline comparison: `x86_64` (AVX2).

## Attempts

### v1 — 8-lane ZMM, opmask flags & zero-masked error terms (superseded by v2)
- Widened octant reduction and degree-10 minimax polynomial to 512-bit lanes (`8 f64`/iter) with `k1..k6`, `vblendmpd`, `vsubpd {k5}{z}`, and `vaddpd {k5}`.
- `judge check`: **PASS** (88,797 cases).
- `judge compare --against x86_64` (load `8.14 -> 8.48`): `random` **1.86x**, `gradients` **1.86x**, overall **1.861x** `[1.836 - 1.887]`.

### v2 — 2x-unrolled ZMM (16 `f64`/iter), overlapping two `vdivpd` instructions (kept)
- Used `zmm26..zmm31` for the 6 core constants (`pi4_hi/lo`, `abs_mask`, `sign_bit`, `1.0`, `-1.0`) and `{1to8}` broadcasts for rare bounds/coefficients, freeing `zmm0..zmm25` to unroll 2x and issue both 512-bit `vdivpd`s back-to-back while computing `num_lo`, `den_lo`, and `qf`.
- Keeps `.Lvec8` fallback for `8 <= n < 16` and exact scalar fallback for special values and flags.
- `judge check atan2_inexact_f64 --arch x86_64_avx512 --unlocked`: **PASS** (88,797 cases).
- `judge compare atan2_inexact_f64 --arch x86_64_avx512 --against x86_64 --unlocked` (shared VM load `5.36 -> 7.04`):
  - `random`: **1.96x** `[1.91 - 2.01]` (peak **2.00x** at `n=1,024`: `910.1 ns` vs `1.8 us`).
  - `gradients`: **1.97x** `[1.95 - 1.99]` (peak **2.01x** at `n=1,024`: `924.1 ns` vs `1.9 us`).
  - overall: **RESULT: significantly faster (1.966x, 95% interval 1.941 - 1.991)**.
