# cos_inexact_f32 attempts (x86_64)

All runs on an Intel Core i5-14600KF (Linux x86-64, x86-64-v3 AVX2+FMA), with `--unlocked` since the kernel is new (`docs/float32-math-design.md`). Clean-room IEEE-754 single-precision `cos` within 1 ULP of exact (`<= 2 ULP` vs NumPy), no dependency on any C library.

## 1. Baseline: 8-lane AVX2+FMA 4-term Cody-Waite + Knuth TwoSum + 192-bit Payne-Hanek fallback

- **Idea:** 8-lane AVX2+FMA loop (`.Lvec8`). Fast path (`|x| < 16384.0f`): 4-term exact 10-bit Cody-Waite reduction modulo `pi/2` with one Knuth `TwoSum` and `FastTwoSum` into `(r, rl)`, branchless unified degree-4-in-`r^2` 2-way Horner polynomial selecting sine (`s3..s9`) or cosine (`c4..c10`) by `(q & 1)`, `FastTwoSum(1.0, -0.5*r^2)` for cosine, `rl` compensation, and quadrant sign XOR. Slow path: exact 192-bit Payne-Hanek reduction in `float64` (`.Lsc_ph`) for `|x| >= 16384.0f`, `NaN + FE_INVALID` for `±inf`, quieted NaN for NaN. Fixed four `vblendvps` two-memory-operand errors and one `vsubps` memory-source error so the file assembles cleanly with GNU binutils.
- **check:** pass, 35,780 cases. Dense check vs `float64` reference: max 1 ULP, 97.18% exact, 0 > 1 ULP across 5,000,000 finite elements; NaN/Inf exact.
- **run:** 6.95x [6.89 – 7.00] over naive C overall, 2.13x [2.08 – 2.19] over NumPy. Random at 1,048,576: 651.4 us vs 811.2 us NumPy (1.26x) and 5.85 ms naive C (9.01x); at 16,777,216: 10.88 ms vs 17.41 ms NumPy (1.60x). Solar at 1,048,576: 645.0 us vs 812.8 us NumPy (1.26x) and 7.37 ms naive C (11.40x); at 16,777,216: 10.80 ms vs 17.28 ms NumPy (1.60x). Close placement (out 16 bytes behind in): 0.70x vs apart overall (5.39x vs naive C) — 1,048,576: 691.3 us vs 679.6 us apart (0.98x); 4,194,304: 8.14 ms vs 2.72 ms apart (0.33x, 2.94x vs naive C); 16,777,216: 34.92 ms vs 10.89 ms apart (0.31x, 2.75x vs naive C).
- **Kept:** yes

## 2. SIMD NaN/Inf patching + vectorized float64 3-term Cody-Waite for `|x| < 2^28` with MXCSR.UE guard (#677 Bug 3)

- **Idea:** identical strategy to `sin_inexact_f32`: keep `.Lvec8` fast path unchanged (only jump to `.Lvec8_patch`). Reload signed inputs and save in SysV red zone (`[rsp - 64..-1]`, safe when `out == x` and disjoint from `.Lsc_ph`'s `[rsp - 24..-1]`). No `push r12` / `pop r12` on the normal path; inline `FE_INVALID` on `±inf` and check `MXCSR.UE` bit 4 via `vstmxcsr` before raising `FLT_MIN * FLT_MIN` once on nonzero subnormals inside `.Lvec8_p_f64`. Run float32 fast path when every lane `>= 16384` is `>= 2^28`, else run vectorized AVX2 float64 3-term Cody-Waite (`24+24+53` bits) + unified degree-5/6 polynomial with `cos` quadrant mapping. Shared special path handles NaNs and `±inf` in SIMD and calls Payne-Hanek `.Lscalar` only for finite `|x| >= 2^28`.
- **check:** pass, 35,780 cases (remote Intel Core i5-14600KF). Dense check across `±phase` and 500k uniform `[-2^28, 2^28]`: max 1 ULP vs float64 reference. Exact `errstate` checks (out-of-place and in-place) pass.
- **compare (`--against HEAD`):** `no significant difference (0.999x, 95% interval 0.998 – 1.001)` (previous `push r12` version was `0.993x [0.992 – 0.995]` from 0.3 ns at `n=16..64`).
- **Bug 3 reproducer (1M elements, min of 15, i5-14600KF):** `cos(phase)` 4.517 ms -> 1.223 ms (1.70x vs NumPy 2.075 ms, 3.69x faster than before); `cos(gappy)` 3.424 ms -> 0.954 ms (0.74x vs NumPy 0.707 ms, 3.59x faster than before).
- **Kept:** yes
