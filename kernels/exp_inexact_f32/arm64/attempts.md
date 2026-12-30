# exp_inexact_f32 attempts (arm64)

All runs on an Apple M1 Pro (performance cores), with `--unlocked` since the kernel is new (`docs/float32-math-design.md`). Clean-room IEEE-754 single-precision `exp` within 1 ULP of exact (`<= 3 ULP` vs NumPy), no dependency on any C library.

## 1. Baseline: 2-vector NEON degree-6 minimax + float64 transition-band slow path

- **Idea:** two independent 4-lane NEON vectors (8 elements) per iteration. Fast path (`|x| <= 87.0f`): range reduction with `MAGIC_BIAS = 0x4b40007f`, `LN2_HI = 0x3f317200`, `LN2_LO = 0x35bfbe8e`, and degree-6 minimax polynomial (`c2..c6`) in 2-way Horner form. Slow path handles exact overflow boundary (`0x42b17217` finite vs `0x42b17218` `+inf`), `float64` transition bands `[-104, -87)` and `(87, 88.72284]` for exact subnormal rounding, `±inf`, and NaNs.
- **check:** pass, 35,780 cases. Dense check vs `float64` reference: max 1 ULP, 94.81% exact, 0 > 1 ULP.
- **run:** 4.62x [4.61 – 4.63] over naive C overall, 7.23x [7.21 – 7.25] over NumPy. Random at 1,048,576: 360.2 us vs 1.80 ms NumPy (4.98x) and 1.70 ms naive C (4.72x); at 16,777,216: 5.86 ms vs 28.73 ms NumPy (4.92x). Decay at 1,048,576: 360.2 us vs 1.79 ms NumPy (4.97x) and 1.70 ms naive C (4.72x); at 16,777,216: 5.76 ms vs 28.24 ms NumPy (4.90x). Close placement: 1.00x.
- **Kept:** yes

## 2. SIMD lane-patching for NaN/underflow + float64 transition-band vector path (#677 Bug 3)

- **Idea:** keep `Lvec8` fast path unchanged (only jump to `Lvec8_patch` instead of `Lvec8_slow`). Save originals in `v28..v29`, sanitize special lanes to `+0.0f` (`exp(0.0f) = 1.0f`, no flags), run the fast path, then handle finite pure underflow (`x < -104.0f`, checking `FPSR.UFC` bit 3 before raising `FLT_MIN * FLT_MIN` once) and NaNs (masked `x + x` preserving payload and raising `FE_INVALID` on sNaN) in SIMD. Handle transition bands (`[-104, -87)` and `(87, 88.72283]`) in vectorized `float64` (2x2-lane NEON), then scalar-patch only `±inf` / overflow via `rbit`/`clz` bitmask loop from stack-saved originals (safe when `out == x`).
- **check:** pass, 35,780 cases (unlocked: local `main` stale vs `origin/main`). `delivery check --only exp`: 2,704 cases, 2,675 took, 0 failed. Exact `errstate` checks (out-of-place and in-place) pass for qNaN, sNaN, `-inf`, underflow, overflow, subnormal/overflow bands, and mixed lanes.
- **compare (`--against HEAD`):** `no significant difference (1.000x, 95% interval 0.999 – 1.002)`.
- **Bug 3 reproducer (1M elements, min of 15, Apple M1 Pro):** `exp(gappy)` 2.323 ms -> 1.034 ms (2.33x vs NumPy 2.414 ms); `exp(uf_mix)` 2.336 ms -> 1.116 ms (1.49x vs NumPy 1.660 ms); `exp(uf_all)` 7.222 ms -> 2.005 ms (0.83x vs NumPy 1.661 ms, 3.60x faster than before).
- **Kept:** yes
