# `tanh_inexact_f64` (`x86_64_avx512`)

Target: AMD EPYC 9B45 (Zen 5, `c4d-standard-8`, `threads_per_core=1`). Baseline comparison: `x86_64` (AVX2).

## Attempts

### v1 — 8-lane ZMM, opmask pre-FP masking, `vblendmpd` (superseded by v3)
- Widened Pade `[5/5]` small path and degree-13 `exp(2*a)` medium path to 512-bit lanes with pre-FP integer/opmask masking (zero flags on sNaN/subnormals).
- `judge check`: **PASS** (35,780 cases).
- `judge compare --against x86_64` (load `4.58 -> 4.72`): `random` **1.84x**, `small` **1.56x**, overall **1.693x** `[1.675 - 1.712]`.

### v2 — 16-lane entry check + interleaved `both` (superseded by v3)
- Added 2x-unrolled `.Lvec16_small_only` and `.Lvec16_med_only` plus overlapped Pade `vdivpd` with `exp(2*a)` on `.Lvec8_both`.
- `judge check`: **PASS** (35,780 cases).
- `judge compare --against x86_64` (load `4.52 -> 4.18`): `small` jumped to **1.96x** (peak **2.33x** at 1K), but `random` dropped to **1.63x** because checking 16 lanes up front re-checked mixed vectors. Overall **1.786x** `[1.753 - 1.818]`.

### v3 — 8-lane entry, peek-16 fast paths for pure `small`/`med`, interleaved `both` (kept)
- Always enters `.Lvec8` first so mixed vectors pay zero extra checks; when all 8 lanes are pure `small` (or pure `med`) and `rdx >= 16`, peeks at the next 8 lanes and runs the 2x-unrolled 16-lane path overlapping two `vdivpd` instructions.
- `judge check tanh_inexact_f64 --arch x86_64_avx512 --unlocked`: **PASS** (35,780 cases).
- `judge compare tanh_inexact_f64 --arch x86_64_avx512 --against x86_64 --unlocked` (shared VM load `4.48 -> 4.15`, ref loop drift `3.2%`):
  - `random`: **1.90x** `[1.89 - 1.91]` (peak **2.38x** at `n=262,144`: `259.7 us` vs `619.5 us`).
  - `small`: **1.91x** `[1.81 - 2.01]` (peak **2.22x** at `n=1,024`: `290.6 ns` vs `648.8 ns`).
  - overall: **RESULT: significantly faster (1.902x, 95% interval 1.851 - 1.955)**.
