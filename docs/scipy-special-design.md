# Clean-room SIMD `scipy.special` kernels (`erf`, `erfc`, `expit`)

This document specifies six clean-room, MIT-licensed leaf assembly kernels installed behind `hotkernels.install(inexact=True)` on both ARM64 NEON and x86-64 AVX2+FMA:

1. `erf_inexact_f64(const double *x, double *out, size_t n)`
2. `erf_inexact_f32(const float *x, float *out, size_t n)`
3. `erfc_inexact_f64(const double *x, double *out, size_t n)`
4. `erfc_inexact_f32(const float *x, float *out, size_t n)`
5. `expit_inexact_f64(const double *x, double *out, size_t n)`
6. `expit_inexact_f32(const float *x, float *out, size_t n)`

All six kernels follow the clean-room pattern in [lazy-inexact-design.md](lazy-inexact-design.md), [float32-math-design.md](float32-math-design.md), and [float64-math-design.md](float64-math-design.md): zero external calls, no writable data, in-place aliasing (`out == x`), arbitrary alignment, strict buffer bounds, and zero overhead when `inexact=False`.

## Why these kernels

In [lazy-multicore-design.md](lazy-multicore-design.md), `black_scholes` spends 59.1 ms of 89.0 ms (66%) inside scalar `scipy.special.erf` on an Apple M1 Pro. Expression fusion and multi-core execution of arithmetic alone cannot move `black_scholes` past 1.08x.

On an Apple M1 Pro (SciPy 1.18.1, 1,048,576 elements, best of 10 calls), SciPy runs these ufuncs sequentially:

| Call | `float64` (ms / ns per el) | `float32` (ms / ns per el) |
|---|---:|---:|
| `scipy.special.erf` | 15.24 ms (14.53 ns/el) | 16.46 ms (15.70 ns/el) |
| `scipy.special.erfc` | 11.60 ms (11.06 ns/el) | 12.31 ms (11.74 ns/el) |
| `scipy.special.expit` | 7.87 ms (7.50 ns/el) | 2.41 ms (2.30 ns/el) |

## Special values and floating-point flags

Measured on SciPy 1.18.1 (ARM64 macOS): none of `scipy.special.erf`, `erfc`, or `expit` raises any reported floating-point exception flag (`FE_INVALID`, `FE_DIVBYZERO`, `FE_OVERFLOW`, `FE_UNDERFLOW`) under `np.errstate(all="raise")` on any input, including `sNaN`, `±inf`, subnormals, overflow, and underflow. The binding clears the four reported flags after every call (`hk_clear_reported_float_flags()`).

All six kernels classify `NaN` in integer registers before any floating-point instruction and quiet the payload with `bits | 0x0008000000000000` (`float64`) or `bits | 0x00400000` (`float32`), raising zero flags.

| Kernel | `sNaN` / `qNaN` | `+0.0` / `-0.0` | `±subnormal` | Saturation / underflow | `+inf` / `-inf` |
|---|---|---|---|---|---|
| `erf_inexact_f64` | `qNaN`, no flags | `±0.0` | `x * 2/sqrt(pi)` | `±1.0` for `\|x\| >= 5.9215871957945083` | `±1.0` |
| `erf_inexact_f32` | `qNaN`, no flags | `±0.0f` | `x * 2/sqrt(pi)` | `±1.0f` for `\|x\| >= 3.9192059f` | `±1.0f` |
| `erfc_inexact_f64` | `qNaN`, no flags | `1.0` | `1.0` | `2.0` for `x <= -5.8635847487551684`; `+0.0` for `x >= 27.285` | `0.0` / `2.0` |
| `erfc_inexact_f32` | `qNaN`, no flags | `1.0f` | `1.0f` | `2.0f` for `x <= -3.861f`; `+0.0f` for `x >= 10.0541954f` | `0.0f` / `2.0f` |
| `expit_inexact_f64` | `qNaN`, no flags | `0.5` | `0.5` | `1.0` for `x >= 36.736800569677108`; `+0.0` for `x <= -709.78271289338409` | `1.0` / `0.0` |
| `expit_inexact_f32` | `qNaN`, no flags | `0.5f` | `0.5f` | `1.0f` for `x >= 16.6355324f`; `+0.0f` for `x <= -88.7228394f` | `1.0f` / `0.0f` |

## Accuracy and comparison tolerances

Each kernel targets `<= 1.0–1.5 ULP` from the exact mathematical value across its entire IEEE-754 domain. SciPy 1.18.1 itself has larger errors in two places:

- `scipy.special.erf` on `float64` deviates up to 5 ULP from `math.erf` near `|x| = 0.47`. `erf_inexact_f64` uses `ALLOWED_ULP = 6` in `spec.py` and `ERF_INEXACT_ULP = 6` in `hooks.py`.
- `scipy.special.erfc` on `float64` multiplies `erfcx(x)` by `exp(-x*x)` without compensated squaring, deviating up to 509 ULP from `math.erfc` on `[0.5, 26.64]` and flushing to `0.0` at `x = 26.64174755704633` (instead of `27.285`). Meanwhile, macOS `libm` `math.erfc` itself deviates up to 6 ULP from exact on `[0.5, 3.0)` (for example `-6 ULP` at `x = 1.7576833061205357` and `+3 ULP` at `x = 1.904517906777301`). For `erfc_inexact_f64`, `spec.py` uses `math.erfc` as its oracle with `ALLOWED_ULP = 10` (covering our kernel's `<= 4 ULP` error against exact plus `libm`'s `<= 6 ULP`), while `delivery/cases.py` compares against SciPy with a scaled tolerance (`520 ULP`, floored at `1e-294` across `[26.6, 27.3)`).
- `scipy.special.expit` on `float64` and `float32` deviates up to 2 ULP from exact in the opposite direction of our kernels' `<= 2 ULP` error, so `ALLOWED_ULP = 4` in both `spec.py` files (`EXPIT_INEXACT_ULP = 4`, `EXPIT_F32_INEXACT_ULP = 4` in `hooks.py`). It also flushes to `0.0` at `x <= -709.78271289338409` (`float64`) and `x <= -88.7228394f` (`float32`), where `1 / (1 + exp(-x))` overflows the denominator to `+inf`. Both `expit` kernels match those exact flush-to-zero thresholds so every call matches SciPy.

For example, at `x = 25.300935046752336`, `math.erfc(x) = 2.1869894964686103e-280`, SciPy returns `2.1869894964687349e-280` (509 ULP away), and `erfc_inexact_f64` uses exact `TwoProd(x, x)` to stay within 1.5 ULP of `math.erfc`.

## Algorithms

All six kernels declare `Out("out", ..., alias="x")` so in-place calls (`out=x`) run directly. Main loops unroll two vectors per iteration and load all inputs before storing outputs to avoid store-forwarding stalls on x86-64.

### `expit_inexact_f64` and `expit_inexact_f32`

- `expit_inexact_f64`: masks `NaN`, tiny (`|x| < 2^-55` -> `0.5`), and saturated (`x >= 36.736800569677108` -> `1.0`, `x <= -709.78271289338409` -> `0.0`) lanes in integer registers. On `[-708.0, 36.736800569677108)`, computes `e = exp(-x)` using Cody-Waite reduction modulo `ln(2)` with degree-11 minimax `exp(r)` and `FastTwoSum(1.0, r)`, then returns `1.0 / (1.0 + e)`. A scalar slow path handles `[-709.78271289338397, -708.0)` by splitting `2^k = 2^(k + 512) * 2^-512` to compute subnormal outputs without early underflow.
- `expit_inexact_f32`: same structure with `|x| < 2^-26` -> `0.5f`, `x >= 16.6355324f` -> `1.0f`, `x <= -88.7228394f` -> `0.0f`, fast path on `2^-26 <= |x| <= 87.0f` using 2-term Cody-Waite + degree-6 `exp(-x)` and `1.0f / (1.0f + e)`, and a `float64` scalar slow path on `(-88.7228394f, -87.0f)`.

### `erf_inexact_f64` and `erf_inexact_f32`

Both exploit odd symmetry (`erf(-x) = -erf(x)`), working on `a = |x|` and restoring `sign(x)` at the end.

- `erf_inexact_f64`:
  - `a < 2^-28`: `fma(a, C0_HI, a * C0_LO)` (`C0_HI + C0_LO = 2/sqrt(pi)`).
  - `2^-28 <= a < 1.0`: `fma(a, C0_HI, fma(a, C0_LO, a * t * P(t)))` in `t = a^2` (zero divisions, zero `exp`).
  - `1.0 <= a < 5.9215871957945083`: `1.0 - exp(-a^2) * erfcx(a)` with exact `TwoProd(a, a) -> (a2_hi, a2_lo)`, degree-11 `exp(-a2_hi)`, rational minimax `erfcx(a)`, and residual folding `exp(-a2_hi) * fma(-erfcx, a2_lo, erfcx)`.
  - Homogeneous 4-element vector fast paths dispatch all-small and all-tail quads without computing both branches.
- `erf_inexact_f32`: same structure with `a < 2^-12`, degree-5 polynomial on `[2^-12, 1.0f)`, and `1.0f - exp(-a^2) * erfcx(a)` (degree-6 `exp` + minimax polynomial for `erfcx(a)` in `s = 1 / (a + 2)`) on `[1.0f, 3.9192059f)`.

### `erfc_inexact_f64` and `erfc_inexact_f32`

- `erfc_inexact_f64`:
  - `x <= -5.8635847487551684`: `2.0`; `x >= 27.285`: `+0.0`.
  - `|x| < 0.5`: `1.0 - erf(x)` using `FastTwoSum(1.0, -x * C0_HI)` and a degree-8 polynomial in `x^2` (no cancellation, no division, no `exp`).
  - `0.5 <= |x| < 3.0`: `erfc_pos = exp(-a^2) * erfcx(a)` with `TwoProd(a, a)`, degree-12 `exp(-a2_hi)`, and `[7/7]` rational minimax `erfcx(a)`. Negative `x` returns `2.0 - erfc_pos`.
  - `3.0 <= x < 26.54`: same `TwoProd(a, a)` + degree-12 `exp(-a2_hi)` with a `[6/6]` rational minimax approximation in `1 / a^2` for `a * erfcx(a)`.
  - `26.54 <= x < 27.285` (subnormal band): scalar slow path splits `2^k = 2^(k + 512) * 2^-512` to compute accurate subnormals down to `5e-324`.
- `erfc_inexact_f32`:
  - `x <= -3.8325069f`: `2.0f`; `x >= 10.0541954f`: `+0.0f`.
  - `|x| < 0.5f`: `1.0f - erf(x)` via `FastTwoSum` and degree-4 polynomial in `x^2`.
  - `0.5f <= |x| < 10.0541954f`: promotes to `float64` (where `a^2` is exact), evaluates degree-8 `exp(-a^2)` and `[4/5]` rational minimax `erfcx(a)`, mirrors for negative `x`, and narrows back to `float32` (exact subnormals, no slow path).

## Hook lifecycle and lazy loading

`hotkernels` never imports `scipy` and does not declare `scipy` as a package dependency. The six inner-loop hooks (`scipy.erf.f64`, `scipy.erfc.f64`, `scipy.expit.f64`, `scipy.erf.f32`, `scipy.erfc.f32`, `scipy.expit.f32`) replace the ufunc loops via `PyUFunc_ReplaceLoopBySignature`:

- Under default `install()`, none of the six hooks is applied and `scipy.special` is not watched.
- Under `install(inexact=True)`, if `scipy.special` is already in `sys.modules`, all six hooks are applied and verified immediately with install-time probes (comparing against SciPy's own output on finite domains, checking contiguous, strided, reversed, and in-place calls).
- If `scipy.special` is not yet imported when `install(inexact=True)` runs, `report()` lists the six rows as `waiting: scipy.special is not imported yet`. A generalized `_DeferredModuleFinder` on `sys.meta_path` watches for `scipy.special` (and `bottleneck.reduce`), applies and probes the hooks upon import, and subtracts the probe calls with `binding.forget()` so counters stay clean.
- `get_ufunc()` in `hook_loop.c` uses `PyImport_GetModule` (never `PyImport_ImportModule`) for third-party modules and verifies `PyObject_TypeCheck(ufunc, &PyUFunc_Type)` before touching any loop pointer.
- `loop_remove()` restores the loop on the exact saved ufunc object reference before releasing it.
- Multi-core execution (`install(inexact=True, threads=N)`) works automatically through `dispatch_scipy_unary_inexact_f64` and `dispatch_scipy_unary_inexact_f32` using the shared worker pool.

For example, if a script runs `hotkernels.install(inexact=True)` before `from scipy.special import erf`, importing `scipy.special` activates `erf_inexact_f64` transparently without changing any call site in `black_scholes`.

## Measured results (Apple M1 Pro, ARM64)

Native kernel timings from `uv run judge run <kernel> --unlocked` at 1,048,576 elements (machine shared with CI runner, load average 269–342; Linux x86-64 is verified in CI):

| Kernel | Primary distribution (`n = 1,048,576`) | Secondary distribution (`n = 1,048,576`) |
|---|---|---|
| `erf_inexact_f64` | `4.74 ms` vs `11.92 ms` C (`2.55x`) / `16.21 ms` SciPy (`3.46x`) | `black_scholes`: `4.04 ms` (`2.94x` C / `3.52x` SciPy) |
| `erf_inexact_f32` | `1.70 ms` vs `3.26 ms` C (`1.92x`) / `16.80 ms` SciPy (`10.0x`) | `black_scholes`: `1.46 ms` (`2.80x` C / `11.0x` SciPy) |
| `erfc_inexact_f64` | `9.67 ms` vs `12.90 ms` C (`1.39x`) / `82.03 ms` SciPy (`8.81x`) | `tail`: `2.52 ms` (`4.46x` C / `31.4x` SciPy) |
| `erfc_inexact_f32` | `4.81 ms` vs `13.56 ms` C (`2.78x`) / `12.83 ms` SciPy (`2.63x`) | `tail`: `2.04 ms` (`7.13x` C / `5.87x` SciPy) |
| `expit_inexact_f64` | `1.40 ms` vs `6.89 ms` C (`4.87x`) / `8.07 ms` SciPy (`5.69x`) | `logits`: `1.39 ms` (`4.87x` C / `5.72x` SciPy) |
| `expit_inexact_f32` | `466.6 µs` vs `1.76 ms` C (`3.76x`) / `2.47 ms` SciPy (`5.24x`) | `logits`: `470.5 µs` (`3.72x` C / `5.23x` SciPy) |

End-to-end Python timings from `uv run delivery time --only <op>` (Apple M1 Pro, load average 266–298, `rng.standard_normal` inputs):

| Call | Elements | `float64` (SciPy -> hotkernels) | `float32` (SciPy -> hotkernels) |
|---|---:|---:|---:|
| `scipy.special.erf(x)` | 16 / 4,096 / 1,048,576 | `1.10x` / `2.49x` / **3.51x** (`13.7 ms -> 3.9 ms`) | `1.25x` / `6.66x` / **10.64x** (`14.9 ms -> 1.4 ms`) |
| `scipy.special.erfc(x)` | 16 / 4,096 / 1,048,576 | `1.05x` / `2.34x` / **1.73x** (`14.4 ms -> 8.33 ms`) | `1.15x` / `3.44x` / **2.12x** (`15.2 ms -> 7.13 ms`) |
| `scipy.special.expit(x)` | 16 / 4,096 / 1,048,576 | `1.10x` / `4.04x` / **5.68x** (`7.91 ms -> 1.39 ms`) | `1.14x` / `4.39x` / **5.20x** (`2.39 ms -> 459 µs`) |

End-to-end 1,048,576-option Black-Scholes European call pricing on Apple M1 Pro (best of 7 runs):

| Formula | Plain NumPy + SciPy | `install(inexact=True)` | `install(inexact=True, threads=4)` |
|---|---:|---:|---:|
| `black_scholes` (`sp.erf`) | `38.51 ms` | `17.52 ms` (**2.20x**) | `9.87 ms` (**3.90x**) |
| `black_scholes` (`sp.erfc`) | `38.89 ms` | `25.40 ms` (**1.53x**) | `11.48 ms` (**3.39x**) |
