# exp_inexact_f32 attempts (x86_64)

All runs on an Intel Core i5-14600KF (Linux x86-64, x86-64-v3 AVX2+FMA), with `--unlocked` since the kernel is new (`docs/float32-math-design.md`). Clean-room IEEE-754 single-precision `exp` within 1 ULP of exact (`<= 3 ULP` vs NumPy), no dependency on any C library.

## 1. Baseline: 16-element AVX2+FMA load-ahead degree-6 minimax + float64 transition bands

- **Idea:** two interleaved 8-lane AVX2+FMA vectors (`.Lvec16`, loading both before storing). Fast path (`|x| <= 87.0f`): range reduction with `MAGIC_BIAS = 0x4b40007f`, `LN2_HI = 0x3f317200`, `LN2_LO = 0x35bfbe8e`, degree-6 minimax polynomial (`c2..c6`) in 2-way Horner form. Slow path handles exact overflow boundary (`0x42b17217` finite vs `0x42b17218` `+inf`), `float64` transition bands `[-104, -87)` and `(87, 88.72284]` for exact subnormal rounding, `±inf`, and NaNs.
- **check:** pass, 35,780 cases. Dense check vs `float64` reference: max 1 ULP, 90.89% exact, 0 > 1 ULP across 3,987,111 finite elements; NaN/Inf exact.
- **run:** 11.24x [11.08 – 11.40] over naive C overall, 5.67x [5.51 – 5.84] over NumPy. Random at 1,048,576: 172.8 us vs 636.2 us NumPy (3.71x) and 2.18 ms naive C (12.79x); at 16,777,216: 6.41 ms vs 14.96 ms NumPy (2.28x). Decay at 1,048,576: 167.9 us vs 621.8 us NumPy (3.71x) and 2.20 ms naive C (12.98x); at 16,777,216: 6.45 ms vs 14.58 ms NumPy (2.27x). Close placement (out 16 bytes behind in): 0.82x vs apart overall (8.68x vs naive C) — 1,048,576: 195.4 us vs 211.1 us apart (1.08x); 4,194,304: 3.10 ms vs 1.63 ms apart (0.53x, 3.74x vs naive C); 16,777,216: 13.10 ms vs 6.51 ms apart (0.50x, 3.63x vs naive C).
- **Kept:** yes

## 2. SIMD lane-patching for NaN/underflow with MXCSR.UE guard (#677 Bug 3)

- **Idea:** keep `.Lvec16` fast path unchanged (only jump to `.Lvec16_patch` instead of `.Lvec16_slow`). Save originals in SysV red zone (`[rsp - 64..-1]`, safe when `out == x`), sanitize special lanes to `+0.0f` (`exp(0.0f) = 1.0f`, no flags), run the fast path, then handle finite pure underflow (`0xc2d00001 <= bits <= 0xff7fffff`, checking `MXCSR.UE` bit 4 via `vstmxcsr` before raising `FLT_MIN * FLT_MIN` once so normal-path entry/exit stay identical to `HEAD` and avoid repeated underflow assists) and NaNs (masked `x + x` preserving payload and raising `FE_INVALID` on sNaN) in SIMD. Scalar-patch only remaining lanes (`±inf`, transition bands, overflow) via `bsf` bitmask loop.
- **check:** pass, 35,780 cases (remote Intel Core i5-14600KF). Exact `errstate` checks (out-of-place and in-place) pass for qNaN, sNaN, `-inf`, underflow, overflow.
- **compare (`--against HEAD`):** `no significant difference (1.001x, 95% interval 0.998 – 1.004)` (previous `r11d`-deferred version was `0.995x [0.990 – 0.999]` from 0.1 ns at `n=16`).
- **Bug 3 reproducer (1M elements, min of 15, i5-14600KF):** `exp(gappy)` 1.829 ms -> 0.344 ms (1.55x vs NumPy 0.533 ms); `exp(uf_all)` 5.253 ms -> 1.045 ms (4.32x vs NumPy 4.511 ms); `exp(uf_mix)` 1.864 ms -> 0.336 ms (1.65x vs NumPy 0.555 ms).
- **Kept:** yes
