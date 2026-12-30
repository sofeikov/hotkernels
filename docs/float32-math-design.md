# Clean-room inexact float32 math kernels (`cos`, `sin`, `exp`, `log`, `tanh`, `arctan2`)

All existing inexact math kernels in `hotkernels` (`atan2`, `cos`, `sin`, `exp`, `cbrt`, `pow_int`, `pow`) cover `float64` only. Machine learning, image processing, and audio workloads heavily use `float32`, where ARM64 NEON holds four lanes per vector and x86-64 AVX2 holds eight lanes per vector.

This document specifies six clean-room, MIT-licensed leaf assembly kernels installed behind `hotkernels.install(inexact=True)` on both ARM64 NEON and x86-64 AVX2+FMA:

1. `cos_inexact_f32(const float *x, float *out, size_t n)`
2. `sin_inexact_f32(const float *x, float *out, size_t n)`
3. `exp_inexact_f32(const float *x, float *out, size_t n)`
4. `log_inexact_f32(const float *x, float *out, size_t n)`
5. `tanh_inexact_f32(const float *x, float *out, size_t n)`
6. `arctan2_inexact_f32(const float *y, const float *x, float *out, size_t n)`

All six kernels stay within 1 ULP of the exact mathematical result across the full `float32` domain, allow zero external calls, preserve IEEE-754 special values and floating-point exception flags, and impose zero overhead when `inexact=False`.

## Comparison tolerances against NumPy

Each kernel itself achieves at most 1 ULP error against the correctly rounded `float64` mathematical reference across its full domain. NumPy 2.5.5 uses platform scalar `libm` or SIMD loops whose own `float32` results differ from exact on some inputs:

| Operation | ARM64 NumPy max ULP vs exact | x86-64 NumPy max ULP vs exact (non-AVX-512 / AVX-512 SVML `_la`) | Kernel max ULP vs exact | `ALLOWED_ULP` vs NumPy (`spec.py`, `hooks.py`) |
|---|---|---|---|---|
| `np.cos` (`float32`) | 1 | 1 / up to 4 | 1 | 5 |
| `np.sin` (`float32`) | 1 | 1 / up to 4 | 1 | 5 |
| `np.exp` (`float32`) | 1 | 2 / up to 4 | 1 | 5 |
| `np.log` (`float32`) | 1 | 3 / up to 4 | 1 | 5 |
| `np.tanh` (`float32`) | 1 | 1 / up to 4 | 1 | 5 |
| `np.arctan2` (`float32`) | 1 | 0 / up to 4 | 1 | 5 |

Following the `cbrt_inexact_f64` precedent in [lazy-inexact-design.md](lazy-inexact-design.md), the judge specs and install-time probes allow `1 + 4 = 5` ULP so a kernel within 1 ULP of exact passes against NumPy on ARM64, non-AVX-512 x86-64, and AVX-512 x86-64 (where NumPy 2.5.5 dispatches all six `float32` math ufuncs to Intel SVML low-accuracy `_la` loops, `svml_z0_*_s_la.s`).

## Baseline NumPy timings

Quick baseline of NumPy 2.5.5 on 1,048,576 `float32` elements (best of 10 runs, single call):

| Operation | Input range | Apple M1 Pro (ARM64) | Intel Core i5-14600KF (x86-64) |
|---|---|---|---|
| `np.cos` | `[-6.28, 6.28]` | 1.99 ms (1.90 ns/el) | 1.26 ms (1.20 ns/el) |
| `np.sin` | `[-6.28, 6.28]` | 2.06 ms (1.96 ns/el) | 1.01 ms (0.97 ns/el) |
| `np.exp` | `[-20, 20]` | 1.72 ms (1.64 ns/el) | 0.57 ms (0.54 ns/el) |
| `np.log` | `[0.01, 100]` | 2.33 ms (2.22 ns/el) | 0.88 ms (0.84 ns/el) |
| `np.tanh` | `[-5, 5]` | 1.19 ms (1.14 ns/el) | 1.32 ms (1.25 ns/el) |
| `np.arctan2` | standard normal | 10.72 ms (10.22 ns/el) | 6.98 ms (6.66 ns/el) |

For example, `np.arctan2` on `float32` takes 6.66–10.22 ns per element in NumPy because it falls back to scalar `atan2f`, making it an order of magnitude slower than memory bandwidth.

## Algorithms and special values

All unary kernels declare `Out("out", "f32", alias="x")` so in-place calls (`out == x`) run directly without temporary copies. Main loops unroll to two vectors per iteration (8 elements on ARM64 NEON, 16 elements on x86-64 AVX2) and load all inputs before storing outputs to avoid store-forwarding stalls on close buffer placements.

### `cos_inexact_f32` and `sin_inexact_f32`

- **Fast path (`0 <= |x| < 16384.0f`, bits `< 0x46800000`).** Strip the sign bit (`ax = |x|`); for `sin`, XOR the original sign bit into `neg_mask` so `sin(-0.0) = -0.0`. One unsigned integer compare catches `|x| >= 16384`, `±inf`, and `NaN`.
- **Range reduction.** Compute `k_magic = fmaf(ax, 2/pi, 1.5*2^23)` (`INV_PI2 = 0x3f22f983`, `MAGIC = 0x4b400000`), `k = k_magic - MAGIC`, `q = k_magic & 3`. Subtract four exact Cody–Waite pieces of `pi/2` (`PI2_1 = 0x3fc90000`, `PI2_2 = 0x39fd8000`, `PI2_3 = 0x34a88000`, `PI2_4 = 0x2e85a309`, 10+10+10+24 bits): two plain FMAs for `PI2_1` and `PI2_2`, one Knuth `TwoSum(r2, -k * PI2_3)` yielding `(r3, e3)`, `r_lo = fmaf(-k, PI2_4, e3)`, and `FastTwoSum(r3, r_lo)` into `(r, rl)`.
- **Unified polynomial.** One degree-4-in-`r^2` 2-way Horner polynomial runs per vector, selecting sine or cosine coefficients per lane by `q & 1`:
  - Sine (`s3..s9`): `0xbe2aaaab`, `0x3c088884`, `0xb95007d7`, `0x36366dc8`.
  - Cosine (`c4..c10`): `0x3d2aaaab`, `0xbab60b5c`, `0x37d00890`, `0xb4921563`.
  - Cosine uses `FastTwoSum(1.0f, -0.5f * r^2)` plus `fmaf(r^4, p, fmaf(-r, rl, s_lo))`. Sine uses `r + fmaf(r^3, p, rl)`.
  - Apply the quadrant sign bit: for `cos`, negate when `((q + 1) & 2) != 0`; for `sin`, negate when `(q & 2) != 0` XOR `sign(x)`.
- **Example.** For `x = 100.0f`, `k = 64`, `q = 0`, and the 4-term reduction produces `r ≈ -0.5309649f` with `rl ≈ 6.9e-9f`, accurate to 0 ULP.
- **Slow path.**
  - `NaN`: return `x + x` (quiets `sNaN` and raises `FE_INVALID`).
  - `±inf`: return `x - x` (`qNaN` and raises `FE_INVALID`).
  - `|x| >= 16384.0f`: exact 192-bit Payne–Hanek reduction against four `uint64_t` words of `2/pi` (`0xa2f9836e4e441529`, `0xfc2757d1f534ddc0`, `0xdb6295993c439042`, `0x02fb4b3582ec0000`), evaluated in `float64` and converted to `float32`.
- **Subnormals.** Stay on the fast path, where `r * r` naturally raises `FE_UNDERFLOW` and returns `1.0f` (`cos`) or `x` (`sin`), matching NumPy on both ARM64 and x86-64.

### `exp_inexact_f32`

- **Fast path (`|x| <= 87.0f`, bits `<= 0x42ae0000`).**
  - `MAGIC_BIAS = 1.5*2^23 + 127` (`0x4b40007f`), `INV_LN2 = 0x3fb8aa3b`.
  - `k_magic = fmaf(x, INV_LN2, MAGIC_BIAS)`, `k = k_magic - MAGIC_BIAS`, `scale = bits(k_magic) << 23`.
  - 2-term exact Cody–Waite: `LN2_HI = 0x3f317200`, `LN2_LO = 0x35bfbe8e`, `r = fmaf(-k, LN2_LO, fmaf(-k, LN2_HI, x))`.
  - Degree-6 minimax polynomial (`c2..c6`: `0x3f000000`, `0x3e2aaa47`, `0x3d2aaa2f`, `0x3c091da6`, `0x3ab6d9f2`) via 2-way Horner in `r^2`: `out = (fmaf(r^2, p, r) + 1.0f) * scale`.
- **Slow path.**
  - `NaN`: `x + x` (raises `FE_INVALID` on `sNaN`).
  - `+inf`: `+inf`; `-inf`: `+0.0f` (no flags).
  - `x > 88.722839f` (`bits > 0x42b17217`, where `exp(0x42b17218) = 3.4028245e38 > FLT_MAX`): `FLT_MAX * FLT_MAX` (`+inf` + `FE_OVERFLOW`).
  - `x < -104.0f` (below `ln(2^-150) ≈ -103.972`): `FLT_MIN * FLT_MIN` (`+0.0f` + `FE_UNDERFLOW`).
  - Transition bands `[-104.0f, -87.0f)` and `(87.0f, 88.722839f]`: evaluate `exp` in `float64` (normal `2^k` scaling without splitting) and convert to `float32`, which automatically produces exact subnormals, overflow, `FE_UNDERFLOW`, and `FE_OVERFLOW`.

### `log_inexact_f32`

- **Fast path (all positive normals, `0x00800000 <= bits < 0x7f800000`).**
  - Center the significand around `sqrt(2)/2` using `OFF = 0x3f3504f3`: `tmp = bits - OFF`, `e = (int32_t)tmp >> 23`, `m = (tmp & 0x007fffff) + OFF`, and exact `f = m - 1.0f` in `[sqrt(2)/2 - 1, sqrt(2) - 1]`.
  - Division-free, table-free degree-10 minimax polynomial `log(1 + f) = f + f^2 * P(f)` with 9 coefficients (`c2..c10`: `0xbefffffc`, `0x3eaaaaa8`, `0xbe800214`, `0x3e4cd23c`, `0xbe2a13d7`, `0x3e113415`, `0xbe0795d0`, `0x3e043eb5`, `0xbd9c7423`) evaluated with 2-way Horner in `f^2`.
  - Reconstruct with `LN2_HI = 0x3f317200` and `LN2_LO = 0x35bfbe8e`: `out = fmaf(e, LN2_HI, fmaf(e, LN2_LO, fmaf(f^2, p, f)))`.
- **Example.** For `x = 1.0f` (`0x3f800000`), `e = 0`, `f = 0.0f`, and the result is exact `+0.0f`.
- **Slow path.**
  - Positive subnormals (`0 < bits < 0x00800000`): multiply by `2^24` (`0x4b800000`), subtract `24` from `e`, and run the scalar `float32` polynomial (no flags).
  - `±0.0f`: `-1.0f / 0.0f` (`-inf` + `FE_DIVBYZERO`).
  - `+inf`: `+inf` (no flags).
  - `x < 0.0f` (including `-inf`): `0.0f / 0.0f` (`qNaN` + `FE_INVALID`).
  - `NaN`: `x + x` (raises `FE_INVALID` on `sNaN`).

### `tanh_inexact_f32`

- **Fully branchless SIMD across every `float32` bit pattern.** No scalar slow path is needed.
- **Pre-FP integer masking.** Extract `sign = bits & 0x80000000` and `a = |x|`. Identify `tiny = (a < 2^-12)` (`0x39800000`), `sat = (a >= 9.010914f)` (`0x41102cb4`, the exact smallest `float32` whose `tanh` rounds to `1.0f`), and `is_nan = (a > 0x7f800000)`. Replace all three masked lanes with `0.0f` in integer registers before any floating-point instruction, so `sNaN` raises no `FE_INVALID` and subnormals raise no `FE_UNDERFLOW` (matching NumPy on both architectures).
- **Small range (`2^-12 <= a < 0.625f`, `0x3f200000`).** Degree-11 odd minimax polynomial `a + a^3 * (t1 + a^2*(t2 + a^2*(t3 + a^2*(t4 + a^2*t5))))` via 2-way Horner in `a^4`, with `t1..t5`: `0xbeaaaa9a`, `0x3e0883c0`, `0xbd5c2375`, `0x3ca932ed`, `0xbbbb7407`.
- **Medium range (`0.625f <= a < 9.010914f`).** Compute `1.0f - 2.0f / (exp(2*a) + 1.0f)` using the same degree-6 `exp` polynomial as `exp_inexact_f32` on `z = 2*a` (where `k` always stays in `[1, 27]`, normal in `float32`).
- **Blend.** Select `bits | 0x00400000` for `NaN` (integer quieted, zero flags), `x` for `tiny` (preserves `±0.0f` and subnormals), `1.0f | sign` for `sat` (including `±inf`), and `res | sign` otherwise.

### `arctan2_inexact_f32`

- **Fast path.** Compute magnitudes `ay = |y|`, `ax = |x|`, and swap by integer compare (`ay > ax`) so any `NaN` lands in `u = max(ay, ax)`. Fast path requires `(u == 0 || u in [2^-60, 2^60))` and `(v == 0 || exp(u) - exp(v) < 30)`.
- **Octant reduction.** Mirror `atan2_inexact_f64`: if `v > u * tan(pi/8)` (`TAN_PI8 = 0x3ed413cd`), set `num = v - u`, `den = v + u`, and compute exact `num_lo`, `den_lo`. Otherwise `num = v`, `den = (u == 0) ? 1.0f : u`, `num_lo = den_lo = 0`.
- **Division and polynomial.** Compute `inv_den = 1.0f / den`, `r = num * inv_den`, and one FMA residual `r_lo = ((num - r*den) + (num_lo - r*den_lo)) * inv_den`. Evaluate the degree-9 odd minimax polynomial (`a1..a4`: `0xbeaaaa2d`, `0x3e4c9349`, `0xbe0e2471`, `0x3da525de`) in `t = r^2` via 2-way Horner: `at_lo = fmaf(r * t, poly, r_lo)`.
- **Reconstruction.** Compute `qf = q0 + (red ? s : 0.0f)` where `s = (x_neg ^ swap) ? -1.0f : +1.0f`, then `fmaf(qf, PI4_HI, fmaf(qf, PI4_LO, fmaf(s, r, s * at_lo)))` (`PI4_HI = 0x3f490fdb`, `PI4_LO = 0xb2bbbd2e`), and copy `sign(y)` to the result.
- **Slow path.**
  - `NaN`: return `y + x` (raises `FE_INVALID` on `sNaN`).
  - `±inf`: exact IEEE quadrant angles (`±0`, `±pi/4`, `±pi/2`, `±3pi/4`, `±pi`, no flags).
  - Finite extreme/tiny ratios: promote `(y, x)` to `float64` (every nonzero `float32` is normal in `float64`, so no scaling is needed), compute `atan2` in `float64`, and convert to `float32` (producing exact subnormals and raising `FE_UNDERFLOW` when `|y/x|` underflows `float32`).

## Binding and install-time probes

`hotkernels/src/hotkernels/_binding/hook_loop.c` registers six new inner-loop hooks behind `hotkernels.install(inexact=True)` on both ARM64 and x86-64:

- `loop.cos.f32` -> `cos_inexact_f32`
- `loop.sin.f32` -> `sin_inexact_f32`
- `loop.exp.f32` -> `exp_inexact_f32`
- `loop.log.f32` -> `log_inexact_f32`
- `loop.tanh.f32` -> `tanh_inexact_f32`
- `loop.arctan2.f32` -> `arctan2_inexact_f32`

When `inexact=False`, none of these hooks are applied, so default `install()` pays zero dispatch overhead. When `inexact=True`, each hook handles contiguous operands directly (including in-place `out=x` / `out=y`), and gathers/scatters strided or broadcast operands in 256-element stack blocks (`ARCTAN2_BLOCK`). Partial overlap and zero output step (`reduce`) fall back to NumPy's original loop.

In `hotkernels/src/hotkernels/hooks.py`, each hook has a flag-free self-test probe (avoiding `±inf`, subnormals for `cos`/`sin`, overflow/underflow for `exp`, and `<= 0` for `log`) so `install(inexact=True)` never triggers warnings or errors under `np.errstate(all="raise")`.

## Native verification and measurements

All six kernels pass `uv run judge check --unlocked` on both Apple M1 Pro (ARM64) and Intel Core i5-14600KF (x86-64): 35,780 cases each for the five unary kernels and 88,797 cases for `arctan2_inexact_f32`. Full `uv run delivery check` passes **738,265** calls on ARM64 and **738,412** calls on x86-64.

### Dense accuracy vs `float64` reference

Checked across random, small, wide, and extreme inputs on both architectures (`NaN` and `±inf` exact on every kernel):

| Kernel | ARM64 max ULP | ARM64 exact | ARM64 > 1 ULP | x86-64 max ULP | x86-64 exact | x86-64 > 1 ULP |
|---|---:|---:|---:|---:|---:|---:|
| `cos_inexact_f32` | 1 | 98.57% | 0 | 1 | 97.18% | 0 |
| `sin_inexact_f32` | 1 | 98.57% | 0 | 1 | 97.17% | 0 |
| `exp_inexact_f32` | 1 | 94.81% | 0 | 1 | 90.89% | 0 |
| `log_inexact_f32` | 1 | 99.44% | 0 | 1 | 95.74% | 0 |
| `tanh_inexact_f32` | 1 | 99.04% | 0 | 1 | 94.21% | 0 |
| `arctan2_inexact_f32` | 1 | 93.12% | 0 | 1 | 94.51% | 0 |

### Native kernel timings (`uv run judge run`, 1,048,576 elements)

| Kernel | M1 Pro random | M1 Pro vs NumPy (vs C) | M1 Pro workload | i5-14600KF random | i5-14600KF vs NumPy (vs C) | i5-14600KF workload |
|---|---:|---:|---:|---:|---:|---:|
| `cos_inexact_f32` | 1.08 ms | 1.91x (7.54x) | `solar` 1.89x | 651 us | 1.26x (9.01x) | `solar` 1.26x |
| `sin_inexact_f32` | 1.11 ms | 1.85x (6.78x) | `solar` 1.83x | 656 us | 1.20x (8.66x) | `solar` 1.54x |
| `exp_inexact_f32` | 360 us | 4.98x (4.72x) | `decay` 4.97x | 173 us | 3.71x (12.8x) | `decay` 3.71x |
| `log_inexact_f32` | 467 us | 5.06x (4.67x) | `wide` 5.08x | 218 us | 4.23x (8.48x) | `wide` 4.26x |
| `tanh_inexact_f32` | 1.02 ms | 1.20x (3.76x) | `activations` 1.21x | 532 us | 2.56x (5.82x) | `activations` 2.77x |
| `arctan2_inexact_f32` | 1.28 ms | 8.64x (8.48x) | `gradients` 9.68x | 780 us | 8.98x (9.58x) | `gradients` 9.82x |

On ARM64, every kernel reports 1.00x in the close-output table (output 16 bytes behind input). On x86-64, all six kernels stay at 0.98x–1.08x up to 1M elements and slow to 0.25x–0.53x at 4M–16M elements (still 1.84x–3.74x faster than naive C); `attempts.md` logs each table.

### End-to-end Python timings (`uv run delivery time`, 1,048,576 `float32` elements)

| Statement | M1 Pro NumPy | M1 Pro `hotkernels` | Speedup | i5-14600KF NumPy | i5-14600KF `hotkernels` | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `np.cos(x)` | 2.02 ms | 1.06 ms | **1.90x** | 758 us | 641 us | **1.18x** |
| `np.sin(x)` | 2.00 ms | 1.10 ms | **1.82x** | 725 us | 631 us | **1.15x** |
| `np.exp(x)` | 1.75 ms | 354 us | **4.94x** | 561 us | 165 us | **3.40x** |
| `np.log(x)` | 2.33 ms | 462 us | **5.04x** | 866 us | 212 us | **4.09x** |
| `np.tanh(x)` | 1.21 ms | 1.01 ms | **1.19x** | 1.31 ms | 529 us | **2.48x** |
| `np.arctan2(y, x)` | 10.7 ms | 1.25 ms | **8.52x** | 6.99 ms | 768 us | **9.11x** |

At 16 elements from Python, the speedups are 1.70x–1.96x on M1 Pro and 1.72x–2.98x on i5-14600KF.

## What changed in the building

- **Cyclic tolerance for `np.rad2deg(np.arctan2(y, x)) % 180`.** On ARM64 macOS, Apple `libm` returns `0x40490fda` (`3.1415925f`, 179.99998° mod 180) for `atan2f(0.0f, -x)`, while Linux glibc and the correctly rounded `float32` value of $\pi$ give `0x40490fdb` (`3.1415927f`, 0.0° mod 180). Both kernels keep `0x40490fdb`. `_DegreesTolerance` in `delivery/cases.py` adds `tolerance_wrap = 180.0` so `delivery/check.py` compares wrapped angles modulo 180°.
- **Subnormal `FE_UNDERFLOW` in x86-64 `cos`/`sin` scalar tail.** The x86-64 `.Lscalar` path in `cos_inexact_f32` and `sin_inexact_f32` promoted `r` to `float64` before squaring, skipping the `FE_UNDERFLOW` flag that `.Lvec8` and glibc `cosf`/`sinf` raise on subnormal and tiny inputs (`1e-40`, `1e-20`). Adding `vmulss xmm3, xmm1, xmm1` right after computing `r` aligns `.Lscalar` with `.Lvec8` and glibc.
- **ARM64 `tanh_inexact_f32` reciprocal tuning.** Two attempts replacing `fdiv.4s` with `frecpe.4s` plus two Newton-Raphson `frecps.4s` steps (both 8-wide and 4-wide) regressed on Apple M1 Pro (3.76x → 3.35x and 3.22x vs naive C), so the kernel keeps `Lvec4` with `fdiv.4s`.
- **Promoted Python `list` layouts in `delivery/cases.py`.** `unary_inexact_cases` now selects the `float64` tolerance whenever a `list` layout promotes elements to `float64` (matching `cbrt_inexact_f64`).
- **AVX-512 Intel SVML `_la` tolerance against NumPy.** On AVX-512 x86-64 CI runners, NumPy 2.5.5 dispatches all six `float32` math ufuncs to Intel SVML low-accuracy (`_la`) loops (`svml_z0_*_s_la.s`, such as `__svml_atan2f16`), which deviate up to 4 ULP from exact. Because our kernels stay within 1 ULP of exact, all six specs and `hooks.py` probes allow `5` ULP against NumPy (`_DegreesTolerance` allows `6` ULP of `180.0` degrees).
- **Odd-length strided slice in `_arctan2_f32_probe`.** `hooks.py` trims `y` to an even length (`n_even`) before pairing `y[:n_even:2]` with `x[1:n_even:2]`.
- **SIMD lane-patching and medium-angle `float64` path.** On `exp_inexact_f32`, `log_inexact_f32`, `sin_inexact_f32`, and `cos_inexact_f32`, vectors that contain special lanes now sanitize those lanes, run the vector fast path, and patch only the special lanes (`NaN`, `±0.0`, pure underflow, and negative `log` in SIMD; `exp` transition bands `[-104, -87)` and `(87, 88.72283]` in `float64` on ARM64; scalar fallback only for remaining lanes). On `sin_inexact_f32` and `cos_inexact_f32`, vectors with angles in `[16384, 2^28)` run a vectorized `float64` 3-term Cody–Waite reduction (`24+24+53` bits) with degree-5/6 polynomials, reserving Payne–Hanek for finite `|x| >= 2^28`.
