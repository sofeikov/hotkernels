# `exp_inexact_f64` (`x86_64_avx512`)

Target: AMD EPYC 9B45 (Zen 5, `c4d-standard-8`, `threads_per_core=1`). Baseline comparison: `x86_64` (AVX2).

## Attempts

### v1 — 2x-unrolled ZMM (16 `f64`/iter), `zmm16..zmm31` constants, opmask domain check (kept)
- Widened Cody-Waite reduction (`k_magic = fma(x, INV_LN2, MAGIC_BIAS)`, `scale = bits << 52`), degree-11 2-way Horner, and `FastTwoSum(1.0, r)` to 512-bit lanes (`zmm`).
- Held 16 hot constants permanently in `zmm16..zmm31` with zero memory broadcasts in the main loop (except `c11`/`c12` hoisted before Horner).
- Replaced `vpor + vptest` fast-path check with `vpcmpuq k1/k2` + `kortestw k1, k2`.
- Scalar fallback only touches `xmm0..xmm5`, keeping `zmm16..zmm31` live across slow paths.
- Uses `.size exp_inexact_f64, .-exp_inexact_f64`, `vzeroupper` before `ret`, and `.section .note.GNU-stack,"",@progbits`.
- `judge check exp_inexact_f64 --arch x86_64_avx512 --unlocked`: **PASS** (35,780 cases).
- `judge compare exp_inexact_f64 --arch x86_64_avx512 --against x86_64 --unlocked` (shared VM load `9.92 -> 9.74`):
  - `random`: **1.94x** `[1.91 - 1.96]` (peak **2.15x** at `n=16,384`: `5.3 us` vs `11.5 us`).
  - `decay`: **1.95x** `[1.93 - 1.97]` (peak **2.12x** at `n=1,024`: `342.9 ns` vs `724.8 ns`).
  - overall: **RESULT: significantly faster (1.943x, 95% interval 1.924 - 1.962)**.
