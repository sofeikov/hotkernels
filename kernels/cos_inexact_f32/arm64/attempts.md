# cos_inexact_f32 attempts (arm64)

All runs on an Apple M1 Pro (performance cores), with `--unlocked` since the kernel is new (`docs/float32-math-design.md`). Clean-room IEEE-754 single-precision `cos` within 1 ULP of exact (`<= 2 ULP` vs NumPy), no dependency on any C library.

## 1. Baseline: 2-vector NEON 4-term Cody-Waite + Knuth TwoSum + 192-bit Payne-Hanek fallback

- **Idea:** two independent 4-lane NEON vectors (8 elements) per iteration. Fast path (`|x| < 16384.0f`): 4-term exact 10-bit Cody-Waite reduction modulo `pi/2` (`0x3fc90000`, `0x39fd8000`, `0x34a88000`, `0x2e85a309`) with one Knuth `TwoSum` and `FastTwoSum` into `(r, rl)`, then a branchless unified degree-4-in-`r^2` 2-way Horner polynomial selecting sine (`s3..s9`) or cosine (`c4..c10`) by `(q & 1)`, `FastTwoSum(1.0, -0.5*r^2)` for cosine, `rl` compensation, and quadrant sign XOR. Slow path: exact 192-bit Payne-Hanek reduction in `float64` for `|x| >= 16384.0f` (up to `FLT_MAX`), `NaN + FE_INVALID` for `±inf`, quieted NaN for NaN.
- **check:** pass, 35,780 cases. Dense check vs `float64` reference: max 1 ULP, 98.57% exact, 0 > 1 ULP.
- **run:** 5.31x [5.14 – 5.48] over naive C overall, 2.75x [2.74 – 2.76] over NumPy. Random at 1,048,576: 1.08 ms vs 2.06 ms NumPy (1.91x) and 8.15 ms naive C (7.54x); at 16,777,216: 17.46 ms vs 33.10 ms NumPy (1.89x). Solar at 1,048,576: 1.08 ms vs 2.05 ms NumPy (1.89x) and 8.47 ms naive C (7.82x); at 16,777,216: 17.37 ms vs 32.83 ms NumPy (1.89x). Close placement: 1.00x.
- **Kept:** yes

## 2. SIMD NaN/Inf patching + vectorized float64 3-term Cody-Waite for `|x| < 2^28` (#677 Bug 3)

- **Idea:** identical strategy to `sin_inexact_f32`: keep `Lvec8` fast path unchanged (jump to `Lvec8_patch`), sanitize huge/inf/NaN lanes to `+0.0f` for float32 fast path when no lane is in `[16384, 2^28)`, else run vectorized float64 3-term Cody-Waite (`24+24+53` bits) + unified degree-5/6 polynomial with `cos` quadrant mapping (`pick_sin = (q & 1) != 0`, `neg = ((q+1) & 2) << 62`) and deferred `FE_UNDERFLOW` on nonzero subnormals. Shared special path handles NaNs (masked `x + x`) and `±inf` (`qNaN` + deferred `FE_INVALID`) in SIMD, and calls Payne-Hanek `Lscalar` only for finite `|x| >= 2^28`.
- **check:** pass, 35,780 cases (unlocked: local `main` stale vs `origin/main`). `delivery check --only cos`: 2,701 cases, 2,672 took, 0 failed. Dense check across `±phase`, 500k uniform `[-2^28, 2^28]`, and CF worst-case `42781604.0`: max 1 ULP vs float64 reference, 0 NaN mismatch. Exact `errstate` checks (out-of-place and in-place) pass.
- **compare (`--against HEAD`):** `no significant difference (1.001x, 95% interval 0.997 – 1.005)`.
- **Bug 3 reproducer (1M elements, min of 15, Apple M1 Pro):** `cos(phase)` 5.000 ms -> 2.029 ms (1.28x vs NumPy 2.596 ms); `cos(gappy)` 5.199 ms -> 1.715 ms (1.17x vs NumPy 2.007 ms).
- **Kept:** yes
