# `exp_inexact_f32` (`x86_64_avx512`)

Target: AMD EPYC 9B45 (Zen 5, `c4d-standard-8`, `threads_per_core=1`). Baseline comparison: `x86_64` (AVX2).

## Attempts

### v1 — 2x-unrolled ZMM (32 `f32`/iter), all constants in `zmm16..zmm27`, opmask domain check (kept)
- Widened 2-term Cody-Waite reduction and degree-6 2-way Horner to 512-bit lanes (`16 f32` per `zmm`, unrolled 2x = `32 f32`/iter).
- Kept all 12 hot constants permanently in `zmm16..zmm27` (zero memory reloads inside the main loop).
- Replaced `vpor + vptest` with `vpcmpud k1/k2` + `kortestw k1, k2`.
- Scalar fallback preserves `zmm16..zmm27` across slow paths.
- `judge check exp_inexact_f32 --arch x86_64_avx512 --unlocked`: **PASS** (35,780 cases).
- `judge compare exp_inexact_f32 --arch x86_64_avx512 --against x86_64 --unlocked` (shared VM load `9.78 -> 9.40`, ref loop drift `5.0%`):
  - `random`: **1.84x** `[1.81 - 1.87]` (peak **2.23x** at `n=4,096`: `405.4 ns` vs `898.1 ns`).
  - `decay`: **1.84x** `[1.83 - 1.86]` (peak **2.22x** at `n=16,384`: `1.6 us` vs `3.5 us`).
  - overall: **RESULT: significantly faster (1.840x, 95% interval 1.827 - 1.854)**.

### v2 — SIMD lane-patching for NaN/underflow in `.Lvec32_patch` (#677 Bug 3)
- Kept `.Lvec32` fast path unchanged (only jump to `.Lvec32_patch` instead of `.Lvec32_slow`).
- Saved original inputs in free `zmm28..zmm29`, sanitized special lanes via `knotw`/`vmovaps{k}{z}` to `+0.0f`, handled pure underflow (`0xc2d00001 <= bits <= 0xff7fffff`, deferring `FE_UNDERFLOW` via `r11d` to `.Ldone`) and NaNs (`vaddps zmm{k}, zmm_orig, zmm_orig`) in SIMD, and patched only remaining `±inf`/transition/overflow lanes via `bsf` loop from stack-saved `zmm28..zmm29`.
- `judge check exp_inexact_f32 --arch x86_64_avx512 --static-only`: **PASS** (lint, ISA level, symbols, ELF, stack checks).
- Not executed on native AVX-512 hardware (remote test host is i5-14600KF, AVX2 only).
