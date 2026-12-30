# sin_inexact_f32 attempts (x86_64)

All runs on an Intel Core i5-14600KF (Linux x86-64, x86-64-v3 AVX2+FMA), with `--unlocked` since the kernel is new (`docs/float32-math-design.md`). Clean-room IEEE-754 single-precision `sin` within 1 ULP of exact (`<= 2 ULP` vs NumPy), no dependency on any C library.

## 1. Baseline: 8-lane AVX2+FMA 4-term Cody-Waite + Knuth TwoSum + 192-bit Payne-Hanek fallback

- **Idea:** 8-lane AVX2+FMA loop (`.Lvec8`). Fast path (`|x| < 16384.0f`): 4-term exact 10-bit Cody-Waite reduction modulo `pi/2` with one Knuth `TwoSum` and `FastTwoSum` into `(r, rl)`, branchless unified degree-4-in-`r^2` 2-way Horner polynomial selecting sine (`s3..s9`) or cosine (`c4..c10`) by `(q & 1)`, `FastTwoSum(1.0, -0.5*r^2)` for cosine, `rl` compensation, and quadrant sign XOR combined with input sign. Slow path: exact 192-bit Payne-Hanek reduction in `float64` (`.Lsc_ph`) for `|x| >= 16384.0f`, `NaN + FE_INVALID` for `±inf`, quieted NaN for NaN. Fixed four `vblendvps` two-memory-operand errors and one `vsubps` memory-source error so the file assembles cleanly with GNU binutils.
- **check:** pass, 35,780 cases. Dense check vs `float64` reference: max 1 ULP, 97.17% exact, 0 > 1 ULP across 5,000,000 finite elements; NaN/Inf exact.
- **run:** 6.52x [6.46 – 6.58] over naive C overall, 2.06x [1.97 – 2.15] over NumPy. Random at 1,048,576: 655.6 us vs 787.1 us NumPy (1.20x) and 5.68 ms naive C (8.66x); at 16,777,216: 10.99 ms vs 17.42 ms NumPy (1.58x). Solar at 1,048,576: 643.4 us vs 799.7 us NumPy (1.54x) and 7.31 ms naive C (11.26x); at 16,777,216: 10.92 ms vs 17.08 ms NumPy (1.57x). Close placement (out 16 bytes behind in): 0.71x vs apart overall (5.02x vs naive C) — 1,048,576: 693.4 us vs 692.5 us apart (1.00x); 4,194,304: 8.18 ms vs 2.76 ms apart (0.34x, 2.87x vs naive C); 16,777,216: 35.08 ms vs 10.86 ms apart (0.31x, 2.69x vs naive C).
- **Kept:** yes

## 2. SIMD NaN/Inf patching + vectorized float64 3-term Cody-Waite for `|x| < 2^28` (#677 Bug 3)

- **Idea:** keep `.Lvec8` fast path (`|x| < 16384.0f`) unchanged (only jump to `.Lvec8_patch`). Reload signed inputs and save in SysV red zone (`[rsp - 64..-1]`, safe when `out == x` and disjoint from `.Lsc_ph`'s `[rsp - 32..-1]`). If every lane `>= 16384` is `>= 2^28` (e.g. `sin(gappy)`), sanitize huge lanes to `+0.0f` and run the float32 fast path; otherwise run vectorized AVX2 float64 3-term Cody-Waite (`24+24+53` bits) + unified degree-5/6 polynomial (`ds3..ds11`/`dc4..dc12`), preserving `sign(x)` and deferring `FE_UNDERFLOW` on nonzero subnormals. Shared special path handles NaNs (masked `x + x`) and `±inf` (`qNaN` + deferred `FE_INVALID`) in SIMD, and calls Payne-Hanek `.Lscalar` only for finite `|x| >= 2^28` via `bsf` bitmask loop.
- **check:** pass, 35,780 cases (remote Intel Core i5-14600KF). Dense check across `±phase` and 500k uniform `[-2^28, 2^28]`: max 1 ULP vs float64 reference. Exact `errstate` checks (out-of-place and in-place) pass.
- **compare (`--against HEAD`):** `no significant difference (1.000x, 95% interval 0.999 – 1.000)`.
- **Bug 3 reproducer (1M elements, min of 15, i5-14600KF):** `sin(phase)` 4.903 ms -> 1.232 ms (0.93x vs NumPy 1.150 ms, 3.98x faster than before); `sin(gappy)` 3.621 ms -> 1.012 ms (0.69x vs NumPy 0.701 ms, 3.58x faster than before).
- **Kept:** yes
