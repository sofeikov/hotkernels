# sin_inexact_f32 attempts (arm64)

All runs on an Apple M1 Pro (performance cores), with `--unlocked` since the kernel is new (`docs/float32-math-design.md`). Clean-room IEEE-754 single-precision `sin` within 1 ULP of exact (`<= 2 ULP` vs NumPy), no dependency on any C library.

## 1. Baseline: 2-vector NEON 4-term Cody-Waite + Knuth TwoSum + 192-bit Payne-Hanek fallback

- **Idea:** two independent 4-lane NEON vectors (8 elements) per iteration. Fast path (`|x| < 16384.0f`): 4-term exact 10-bit Cody-Waite reduction modulo `pi/2` with one Knuth `TwoSum` and `FastTwoSum` into `(r, rl)`, branchless unified degree-4-in-`r^2` 2-way Horner polynomial selecting sine (`s3..s9`) or cosine (`c4..c10`) by `(q & 1)`, `FastTwoSum(1.0, -0.5*r^2)` for cosine, `rl` compensation, and quadrant sign XOR combined with input sign. Slow path: exact 192-bit Payne-Hanek reduction in `float64` for `|x| >= 16384.0f`, `NaN + FE_INVALID` for `±inf`, quieted NaN for NaN.
- **check:** pass, 35,780 cases. Dense check vs `float64` reference: max 1 ULP, 98.57% exact, 0 > 1 ULP.
- **run:** 3.21x [3.19 – 3.23] over naive C overall, 2.66x [2.65 – 2.67] over NumPy. Random at 1,048,576: 1.11 ms vs 2.07 ms NumPy (1.85x) and 7.60 ms naive C (6.78x); at 16,777,216: 17.82 ms vs 32.72 ms NumPy (1.83x). Solar at 1,048,576: 1.11 ms vs 2.03 ms NumPy (1.83x) and 2.73 ms naive C (2.46x); at 16,777,216: 17.97 ms vs 32.74 ms NumPy (1.82x). Close placement: 1.00x.
- **Kept:** yes

## 2. SIMD NaN/Inf patching + vectorized float64 3-term Cody-Waite for `|x| < 2^28` (#677 Bug 3)

- **Idea:** keep `Lvec8` fast path (`|x| < 16384.0f`) unchanged (only jump to `Lvec8_patch`). Reload signed inputs and save to stack (safe when `out == x`). Note `PI2_1..PI2_3` in float32 only have 8–9 sig bits so float32 Cody-Waite cannot reach `phase` (~142,476 rad) without losing exactness. If every lane `>= 16384` is actually `>= 2^28` (incl. `±inf`/NaN, e.g. `sin(gappy)`), sanitize huge lanes to `+0.0f` and run the float32 fast path; otherwise (at least one lane in `[16384, 2^28)`, e.g. `sin(phase)`), run a vectorized float64 3-term Cody-Waite (`24+24+53` bits, exact for `|k| < 2^29`, worst rel err `4.3e-16` on CF convergents `< 2^28`) + unified degree-5/6 polynomial (`ds3..ds11`/`dc4..dc12`), preserving `sign(x)` and deferring `FE_UNDERFLOW` if any lane is a nonzero subnormal. Shared special path handles NaNs (masked `x + x`) and `±inf` (`qNaN` + deferred `FE_INVALID`) in SIMD, and calls Payne-Hanek `Lscalar` only for finite `|x| >= 2^28` via `rbit`/`clz` bitmask loop.
- **check:** pass, 35,780 cases (unlocked: local `main` stale vs `origin/main`). `delivery check --only sin`: 2,704 cases, 2,675 took, 0 failed. Dense check across `±phase`, 500k uniform `[-2^28, 2^28]`, and CF worst-case `42781604.0`: max 1 ULP vs float64 reference, 0 NaN mismatch. Exact `errstate` checks (out-of-place and in-place) pass.
- **compare (`--against HEAD`):** `no significant difference (0.999x, 95% interval 0.996 – 1.003)`.
- **Bug 3 reproducer (1M elements, min of 15, Apple M1 Pro):** `sin(phase)` 5.474 ms -> 2.191 ms (1.02x vs NumPy 2.230 ms); `sin(gappy)` 5.244 ms -> 1.794 ms (1.08x vs NumPy 1.934 ms).
- **Kept:** yes
