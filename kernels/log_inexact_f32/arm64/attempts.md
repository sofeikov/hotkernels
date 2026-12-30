# log_inexact_f32 attempts (arm64)

All runs on an Apple M1 Pro (performance cores), with `--unlocked` since the kernel is new (`docs/float32-math-design.md`). Clean-room IEEE-754 single-precision `log` within 1 ULP of exact (`<= 4 ULP` vs NumPy), no dependency on any C library.

## 1. Baseline: 2-vector NEON centered degree-10 2-way Horner (no table, no division)

- **Idea:** two independent 4-lane NEON vectors (8 elements) per iteration. Fast path for positive normals (`0x00800000 <= bits < 0x7f800000`): subtract `OFF = 0x3f3504f3` (`sqrt(2)/2`) to extract unbiased exponent `k` and mantissa `m` in `[sqrt(2)/2, sqrt(2)]`, then evaluate a degree-10 polynomial in `f = m - 1` via 2-way Horner and add `k * LN2`. Zero lookup tables and zero divisions. Slow path handles subnormals (normalize via `x * 2^25`), `±0` (`-inf + FE_DIVBYZERO`), negative inputs (`NaN + FE_INVALID`), `+inf`, and NaNs.
- **check:** pass, 35,780 cases. Dense check vs `float64` reference: max 1 ULP, 99.44% exact, 0 > 1 ULP.
- **run:** 4.61x [4.59 – 4.62] over naive C overall, 7.00x [6.97 – 7.03] over NumPy. Random at 1,048,576: 467.4 us vs 2.35 ms NumPy (5.06x) and 2.18 ms naive C (4.67x); at 16,777,216: 7.62 ms vs 38.27 ms NumPy (5.01x). Wide at 1,048,576: 474.2 us vs 2.40 ms NumPy (5.08x) and 2.21 ms naive C (4.67x); at 16,777,216: 7.45 ms vs 37.68 ms NumPy (5.04x). Close placement: 1.00x.
- **Kept:** yes

## 2. SIMD lane-patching for zeros, NaNs, and negatives (#677 Bug 3)

- **Idea:** keep `Lvec8` fast path unchanged (only jump to `Lvec8_patch` instead of `Lvec8_slow`). Save originals to stack (safe when `out == x`), sanitize special lanes to `+1.0f` (`log(1.0f) = +0.0f`, no flags), run the fast path, then handle `±0.0f` (`-inf` + deferred `FE_DIVBYZERO`), NaNs (masked `x + x` preserving payload and raising `FE_INVALID` on sNaN), and negatives incl. `-inf` (`qNaN` + deferred `FE_INVALID`) in SIMD, raising deferred flags once at `Ldone`. Scalar-patch only positive subnormals and `+inf` via `rbit`/`clz` bitmask loop.
- **check:** pass, 35,780 cases (unlocked: local `main` stale vs `origin/main`). `delivery check --only log`: 2,704 cases, 2,675 took, 0 failed. Exact `errstate` checks (out-of-place and in-place) pass for qNaN, sNaN, `±0.0`, `-1.0`, `+inf`.
- **compare (`--against HEAD`):** `no significant difference (1.002x, 95% interval 0.998 – 1.007)`.
- **Bug 3 reproducer (1M elements, min of 15, Apple M1 Pro):** `log(counts)` 4.525 ms -> 0.826 ms (5.82x vs NumPy 4.805 ms); `log(gappy)` 2.508 ms -> 1.192 ms (2.46x vs NumPy 2.938 ms).
- **Kept:** yes
