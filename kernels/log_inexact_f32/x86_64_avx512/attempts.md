# `log_inexact_f32` (`x86_64_avx512`)

Target: AMD EPYC 9B45 (Zen 5, `c4d-standard-8`, `threads_per_core=1`). Baseline comparison: `x86_64` (AVX2).

## Attempts

### v1 — 2x-unrolled ZMM (32 `f32`/iter), all constants in `zmm16..zmm31`, unsigned range check (kept)
- Widened centered `sqrt(2)/2` normalization and division-free degree-10 minimax polynomial to 512-bit lanes (`16 f32` per `zmm`, unrolled 2x = `32 f32`/iter).
- Simplified positive-normal check to `vpsubd (bits - 0x00800000)` + `vpcmpud >= 0x7f000000`.
- Held all 16 constants and polynomial coefficients permanently in `zmm16..zmm31` (zero memory reloads inside the loop).
- `judge check log_inexact_f32 --arch x86_64_avx512 --unlocked`: **PASS** (35,780 cases).
- `judge compare log_inexact_f32 --arch x86_64_avx512 --against x86_64 --unlocked` (shared VM load `6.77 -> 7.27`, ref loop drift `4.5%`):
  - `random`: **1.85x** `[1.82 - 1.88]` (peak **2.08x** at `n=16,384`: `1.8 us` vs `3.7 us`).
  - `wide`: **1.82x** `[1.79 - 1.86]` (peak **2.08x** at `n=4,096`: `446.8 ns` vs `925.3 ns`).
  - overall: **RESULT: significantly faster (1.839x, 95% interval 1.810 - 1.869)**.

### v2 — SIMD lane-patching for zeros, NaNs, and negatives in `.Lvec32_patch` (#677 Bug 3)
- Kept `.Lvec32` fast path unchanged (only jump to `.Lvec32_patch` instead of `.Lvec32_slow`).
- Saved original inputs on stack (`sub rsp, 136`, preserving `zmm16..zmm31`), sanitized special lanes to `+1.0f` via `vmovaps zmm{k}, zmm20`, handled `±0.0f` (`-inf` + deferred `FE_DIVBYZERO`), NaNs (`vaddps zmm{k}, zmm_orig, zmm_orig`), and negative non-zero non-NaN (`qNaN` + deferred `FE_INVALID`) in SIMD, raising deferred flags once at `.Ldone`. Scalar-patched only positive subnormals and `+inf` via `bsf` loop.
- `judge check log_inexact_f32 --arch x86_64_avx512 --static-only`: **PASS** (lint, ISA level, symbols, ELF, stack checks).
- Not executed on native AVX-512 hardware (remote test host is i5-14600KF, AVX2 only).
