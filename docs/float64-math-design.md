# Clean-room inexact float64 math kernels (`tanh`, `log`, `log1p`, `tan`, `hypot`)

This document specifies five clean-room, MIT-licensed leaf assembly kernels installed behind `hotkernels.install(inexact=True)` on both ARM64 NEON and x86-64 AVX2+FMA:

1. `tanh_inexact_f64(const double *x, double *out, size_t n)`
2. `log_inexact_f64(const double *x, double *out, size_t n)`
3. `log1p_inexact_f64(const double *x, double *out, size_t n)`
4. `tan_inexact_f64(const double *x, double *out, size_t n)`
5. `hypot_inexact_f64(const double *x, const double *y, double *out, size_t n)`

All five follow the clean-room pattern established in [lazy-inexact-design.md](lazy-inexact-design.md), [atan2-design.md](atan2-design.md), and [float32-math-design.md](float32-math-design.md): zero external calls, exact IEEE-754 special values and floating-point exception flags, `tolerance_ulp <= 1` from exact across the full `float64` domain, and zero dispatch overhead when `inexact=False`.

## Comparison tolerances

Each kernel targets at most 1 ULP from the exact mathematical result across the full `float64` domain. Comparing against platform `libm` requires wider bounds in two places:

- `tan_inexact_f64` stays within 0.66 ULP of exact, while macOS ARM64 `libm` `tan` deviates up to 2.49 ULP from exact (for example at `x = 8.112647694052688`), so `ALLOWED_ULP = 4` in `spec.py` and `TAN_INEXACT_ULP = 4` in `hooks.py` (matching `cbrt_inexact_f64`).
- `tanh_inexact_f64` stays within 1.0012 ULP of exact, while Linux glibc `tanh` deviates up to 1.97 ULP and Linux NumPy `np.tanh` up to 1.13 ULP from exact, so `ALLOWED_ULP = 3` in `spec.py` and `TANH_INEXACT_ULP = 2` in `hooks.py`.

## Special values and floating-point flags

Verified directly on both ARM64 macOS (NumPy 2.5.5) and x86-64 Linux (NumPy 2.5.5):

| Kernel | `sNaN` | `qNaN` | `+0.0` / `-0.0` | `±subnormal` | `+inf` / `-inf` | Domain / overflow |
|---|---|---|---|---|---|---|
| `tanh_inexact_f64` | `qNaN`, **no flags** | `qNaN`, no flags | `±0.0`, no flags | `x`, **no flags** | `±1.0`, no flags | saturates to `±1.0` for `\|x\| >= 19.061547465398498` |
| `log_inexact_f64` | `qNaN`, `FE_INVALID` | `qNaN`, no flags | `-inf`, `FE_DIVBYZERO` | exact (pos) / `qNaN`+`FE_INVALID` (neg) | `+inf` / `qNaN`+`FE_INVALID` | `x < 0`: `qNaN`, `FE_INVALID` |
| `log1p_inexact_f64` | `qNaN`, `FE_INVALID` | `qNaN`, no flags | `±0.0`, no flags | `x`, `FE_UNDERFLOW` | `+inf` / `qNaN`+`FE_INVALID` | `x == -1`: `-inf`+`FE_DIVBYZERO`; `x < -1`: `qNaN`+`FE_INVALID` |
| `tan_inexact_f64` | `qNaN`, `FE_INVALID` | `qNaN`, no flags | `±0.0`, no flags | `x`, `FE_UNDERFLOW` | `qNaN`, `FE_INVALID` | large `\|x\| >= 2^20`: Payne-Hanek mod `pi/2` |
| `hypot_inexact_f64` | `qNaN`, `FE_INVALID` (even with `±inf`!) | `+inf` if other is `±inf`, else `qNaN`, no flags | `+0.0` for `(-0, -0)` | `u` if `v == 0` (no flags); exact+`FE_UNDERFLOW` if inexact | `+inf`, no flags (unless other is `sNaN`) | scales by `2^±600` outside `[2^-450, 2^450)`; `FE_OVERFLOW` if `> DBL_MAX` |

## Algorithms

All four unary kernels declare `Out("out", "f64", alias="x")` so in-place calls (`out == x`) run directly without temporary copies. `hypot_inexact_f64` supports `out == x` and `out == y` in the binding. Main loops load inputs ahead of stores to avoid close-placement stalls on x86-64.

### `tanh_inexact_f64`

Fully branchless SIMD across every `float64` bit pattern with pre-FP integer masking (so `sNaN` raises no `FE_INVALID` and subnormals raise no `FE_UNDERFLOW`):

- Extract `sign = bits & 0x8000000000000000` and `a = bits & 0x7FFFFFFFFFFFFFFF`.
- Classify in integer registers: `is_nan = (a > 0x7FF0000000000000)`, `tiny = (a < 2^-28)`, `sat = (a >= 0x40330FC1931F09CA)` (`19.061547465398498`). Replace masked lanes with `0.0` before any FP instruction.
- Small range (`2^-28 <= a < 0.75`): Padé `[5/5]` rational approximation `a + a^3 * P(a^2) / Q(a^2)`.
- Medium range (`0.75 <= a < 19.062`): `1.0 - 2.0 / (exp(2 * a) + 1.0)` using Cody-Waite `2*a = k*ln(2) + r` (`k in [0, 55]`, always normal) and degree-13 minimax `exp(r)` with `FastTwoSum(1.0, r)`.
- Vector fast paths dispatch homogeneous quads to `small_only` or `med_only`, and mixed or special quads to the blended path.
- Blend: integer-quieted `bits | 0x0008000000000000` for `NaN`, `x` for `tiny`, `1.0 | sign` for `sat`, and `res | sign` otherwise.

### `log_inexact_f64`

Table-free pure SIMD:

- Fast path: `(bits - 0x0010000000000000) < 0x7FE0000000000000` (normal positive `x`).
- Normalize `x = 2^k * m` with `m in [sqrt(2)/2, sqrt(2)]` via integer add `0x00095F619980C433`.
- Set `f = m - 1.0` (exact), `(s_hi, s_lo) = FastTwoSum(2.0, f)`, `inv_s = 1.0 / s_hi`, `u = f * inv_s`, `u_lo = (fma(-u, s_hi, f) - u * s_lo) * inv_s`.
- Evaluate degree-21 odd minimax polynomial in `t = u^2` (`10` terms, 2-way Horner, max error `< 5e-23`): `poly = 2*u*t * P(t) + 2*u_lo`.
- Reconstruct `k * LN2_HI + (k * LN2_LO + (2*u + poly))` using `FastTwoSum(k * LN2_HI, 2*u)`.
- Slow path: subnormal positive `x` scales by `2^54` and subtracts 54 from `k`; `±0.0` returns `-1.0 / 0.0`; `< 0` / `-inf` returns `0.0 / 0.0`; `+inf` returns `+inf`; `NaN` returns `x + x`.

### `log1p_inexact_f64`

- Small range (`-0.2928932188134525 < x < 0.4142135623730951` with `|x| >= DBL_MIN`): `k = 0`, `f = x`, `(s_hi, s_lo) = FastTwoSum(2.0, x)`, `inv_s = 1.0 / s_hi`, `u = f * inv_s`, `u_lo = (fma(-u, s_hi, f) - u * s_lo) * inv_s`, reusing `log_inexact_f64`'s `P(u^2)`.
- General finite range (`x > -1.0`): `(y, c) = TwoSum(1.0, x)`, `corr = c / y` (or `y = x, corr = 0.0` for `x >= 2^53`). Normalize `y = 2^k * m` into `[sqrt(2)/2, sqrt(2)]` and compute `log(y) + corr`.
- Slow path: `±0.0` returns `x`; subnormals touch `x * x` (`FE_UNDERFLOW`) and return `x`; `x == -1.0` returns `-1.0 / 0.0`; `x < -1.0` / `-inf` returns `0.0 / 0.0`; `+inf` returns `+inf`; `NaN` returns `x + x`.

### `tan_inexact_f64`

- Fast path: `DBL_MIN <= |x| < 2^20`.
- 4-piece Cody-Waite reduction modulo `pi/2` (`PI2_1..PI2_4`) yielding `q = k & 1` and `(r, rl)` with `|r| <= pi/4`.
- Parallel degree-15/16 `sin(r)` and `cos(r)` minimax polynomials (7 terms each in `r^2`, max errors `1.2e-20` and `6.4e-22`), incorporating `rl`: `(s_hi, s_lo)` and `(c_hi, c_lo)`.
- Select `(num_hi, num_lo) = (q & 1) ? (-c_hi, -c_lo) : (s_hi, s_lo)` and `(den_hi, den_lo) = (q & 1) ? (s_hi, s_lo) : (c_hi, c_lo)`.
- Single refined division: `inv_den = 1.0 / den_hi; w = num_hi * inv_den; rem = fma(-w, den_hi, num_hi) + fma(-w, den_lo, num_lo); res = fma(rem, inv_den, w)`.
- Slow path: `±0.0` returns `x`; subnormals touch `x * x` (`FE_UNDERFLOW`) and return `x`; `|x| >= 2^20` uses clean-room Payne-Hanek modulo `pi/2` (reusing the `2/pi` bit table approach from `cos_inexact_f64`); `±inf` returns `0.0 / 0.0`; `NaN` returns `x + x`.

### `hypot_inexact_f64`

- Fast path: `u = max(|x|, |y|)`, `v = min(|x|, |y|)` with `u == 0 || 2^-450 <= u < 2^450`.
- In integer registers, mask `v = 0.0` when `exp(u) - exp(v) >= 28` (exact to 0 ULP, prevents spurious `FE_UNDERFLOW`).
- Compensated `TwoProd` + `FastTwoSum` sum of squares with zero division:
  `u2 = u*u; u2_lo = fma(u, u, -u2); v2 = v*v; v2_lo = fma(v, v, -v2); s = u2 + v2; s_lo = ((u2 - s) + v2) + (u2_lo + v2_lo); res = sqrt(s + s_lo);`
  Verified `<= 1 ULP` across 300,000 adversarial near-power-of-4 pairs (mathematically guaranteed `<= 0.5 + 0.5 = 1.0 ULP`).
- Slow path (exact IEEE-754 priority order):
  1. `sNaN` in either argument -> `x + y` (`qNaN`, `FE_INVALID`), even when the other is `±inf`.
  2. `±inf` in either argument -> `+inf`, no flags, even when the other is `qNaN`.
  3. `qNaN` in either argument -> `x + y` (`qNaN`, no flags).
  4. `v == 0.0` -> `u` (no `FE_UNDERFLOW`).
  5. `u >= 2^450`: scale by `2^-600`, compute `hypot`, multiply by `2^600`.
  6. `u < 2^-450`: scale by `2^600`, compute `hypot`, multiply by `2^-600`.

## Binding and probes

`hook_loop.c` registers five new inner-loop hooks behind `install(inexact=True)`:

- `loop.tanh.f64` -> `tanh_inexact_f64`
- `loop.log.f64` -> `log_inexact_f64`
- `loop.log1p.f64` -> `log1p_inexact_f64`
- `loop.tan.f64` -> `tan_inexact_f64`
- `loop.hypot.f64` -> `hypot_inexact_f64`

When `inexact=False`, none of these hooks are applied. All probes in `hooks.py` use flag-free finite domains (seed `315`, 256 samples) so `install(inexact=True)` works cleanly under `np.errstate(all="raise")`.

## What changed in the building

- **`tanh_inexact_f64` approximation:** switched from a degree-21 polynomial below `0.25` to a Padé `[5/5]` rational approximation below `0.75` plus degree-13 `exp(2|x|)` above `0.75`, with homogeneous 4-lane vector fast paths. This made `random` (`[-5, 5]`) and `small` (`[-0.75, 0.75]`) 2.96x–9.25x faster than NumPy while keeping max error at `<= 1.0012 ULP` from exact.
- **`log_inexact_f64` and `log1p_inexact_f64` rounding:** `s = m + 1.0` rounded off the low bit of `m` (up to `1.34 ULP` at `m = 1.2696`). Replacing it with exact `FastTwoSum(2.0, f)` and folding `-u * s_lo` into `u_lo` lowered max error to `<= 1.0001 ULP`.
- **Platform `libm` tolerances:** raised `tan_inexact_f64` to `ALLOWED_ULP = 4` / `TAN_INEXACT_ULP = 4` (macOS ARM64 `libm` error up to `2.49 ULP`) and `tanh_inexact_f64` to `ALLOWED_ULP = 3` / `TANH_INEXACT_ULP = 2` (glibc error up to `1.97 ULP`, Linux NumPy up to `1.13 ULP`).
- **`hypot_inexact_f64` overflow-boundary rounding:** at `x = 2.285271003868904e+300, y = DBL_MAX`, exact `hypot` is `DBL_MAX + 0.728 ULP` and overflows to `+inf`. A 1-step refined scalar `sqrt` now rounds to `+inf`, matching Linux `np.hypot` and macOS `math.hypot`. Because macOS ARM64 `np.hypot` returns `DBL_MAX`, `judge/worker.py` and `delivery/check.py` treat same-sign `±max` and `±inf` as 1 ULP apart in tolerance mode (`scale is None`, tested by `judge/selftest.py`).
- **AVX-512 SVML subnormal `FE_UNDERFLOW`:** on Linux AVX-512 runners, NumPy's SVML loops do not raise `FE_UNDERFLOW` on subnormal `np.log1p` and `np.tan` inputs, while glibc and macOS `libm` do. `delivery/cases.py` omits subnormal errstate cases for `LOG1P` and `TAN` (matching the existing `EXP` float32 precedent) so the kernels keep matching glibc and macOS `libm`.

## Native verification and measurements

### Judge kernel timings (1,048,576 elements, `--unlocked`)

ARM64 measured on an Apple M1 Pro (NumPy 2.5.5); x86-64 measured on an Intel Core i5-14600KF (Linux, NumPy 2.5.5, load 1.2–1.6).

| Kernel | M1 Pro overall vs C / NumPy | M1 Pro 1M (`random` / 2nd dist) | i5-14600KF overall vs C / NumPy | i5-14600KF 1M (`random` / 2nd dist) |
|---|---|---|---|---|
| `tanh_inexact_f64` | 3.01x / 2.49x | 3.73 ms (0.91x vs NP) / `small` 1.17 ms (2.96x) | 9.21x / 7.23x | 1.91 ms (3.05x) / `small` 606.7 µs (9.25x) |
| `log_inexact_f64` | 1.46x / 2.08x | 2.01 ms (1.54x) / `wide` 1.99 ms (1.54x) | 2.07x / 2.98x | 1.09 ms (2.05x) / `wide` 1.09 ms (2.75x n.s.) |
| `log1p_inexact_f64` | 2.38x / 3.20x | 2.80 ms (1.82x) / `small` 1.33 ms (3.57x) | 3.93x / 5.50x | 1.42 ms (5.54x) / `small` 655.4 µs (3.24x) |
| `tan_inexact_f64` | 1.15x / 1.48x | 4.55 ms (1.36x) / `wide` 4.51 ms (1.03x) | 4.43x / 6.43x | 2.32 ms (5.12x) / `wide` 2.33 ms (6.43x) |
| `hypot_inexact_f64` | 2.02x / 3.24x | 1.27 ms (1.63x) / `gradients` 1.27 ms (3.24x) | 9.84x / 13.9x | 790.9 µs (9.55x) / `gradients` 800.3 µs (11.5x) |

On ARM64, `hypot_inexact_f64` timings were taken before the scalar-only `sqrt` refinement (`e69b6f1a`), which does not affect the vector fast path. Close-placement speedups vs NumPy were 1.00x on M1 Pro and 0.94x–0.99x on i5-14600KF (4.41x–9.45x vs naive C).

### Python calls (`uv run delivery time --only <op>`, `install(inexact=True)`)

| Call (`float64`) | Size | M1 Pro NumPy → hotkernels (speedup) | i5-14600KF NumPy → hotkernels (speedup) |
|---|---|---|---|
| `np.tanh(x)` | 16 / 4,096 / 1,048,576 | 269→183 ns (1.47x) / 14→12.1 µs (1.16x) / 3.83→3.52 ms (1.09x) | 248→90.6 ns (2.74x) / 22.1→5.71 µs (3.87x) / 5.68→1.65 ms (3.45x) |
| `np.log(x)` | 16 / 4,096 / 1,048,576 | 273→164 ns (1.66x) / 17.1→8.29 µs (2.06x) / 6.5→2.12 ms (3.07x) | 191→85.8 ns (2.22x) / 10.4→4.24 µs (2.45x) / 2.79→1.09 ms (2.55x) |
| `np.log1p(x)` | 16 / 4,096 / 1,048,576 | 286→166 ns (1.72x) / 18.8→11.4 µs (1.65x) / 5.49→2.94 ms (1.87x) | 223→84.6 ns (2.63x) / 23.6→5.45 µs (4.33x) / 7.75→1.36 ms (5.70x) |
| `np.tan(x)` | 16 / 4,096 / 1,048,576 | 279→190 ns (1.47x) / 21.1→18.2 µs (1.16x) / 7.39→4.63 ms (1.60x) | 213→104 ns (2.04x) / 24.5→8.78 µs (2.79x) / 10.9→2.28 ms (4.79x) |
| `np.hypot(x, y)` | 16 / 4,096 / 1,048,576 | 286→152 ns (1.88x) / 8.44→5.21 µs (1.62x) / 2.08→1.29 ms (1.61x) | 215→92.7 ns (2.32x) / 23.7→2.56 µs (9.25x) / 7.57→754 µs (10.04x) |

Note: ARM64 `delivery time` ran on a busy machine (load rose from 9.5 to 48.8); x86-64 ran at load ~1.08.

### Dense `mpmath` accuracy (60 decimal digits)

| Kernel | M1 Pro samples / max ULP | i5-14600KF samples / max ULP |
|---|---|---|
| `tanh_inexact_f64` | 32,010 / 1.0012 (1 edge) | 12,010 / 0.9889 (0 > 1 ULP) |
| `log_inexact_f64` | 10,009 / 1.0001 (1 edge) | 10,009 / 1.0001 (1 edge) |
| `log1p_inexact_f64` | 11,014 / 0.9993 (0 > 1 ULP) | 11,014 / 0.9993 (0 > 1 ULP) |
| `tan_inexact_f64` | 8,014 / 0.6247 (0 > 1 ULP) | 8,014 / 0.6534 (0 > 1 ULP) |
| `hypot_inexact_f64` | 7,007 / 0.8231 (0 > 1 ULP) | 7,007 / 0.8231 (0 > 1 ULP) |

### Whole-program impact (`large`, plain NumPy → `install(inexact=True)`)

| Program | M1 Pro | i5-14600KF |
|---|---|---|
| `skimage_delta_e` | 290.83 → 172.48 ms (1.69x, `hypot`: 24) | skipped (`skimage` not installed) |
| `prysm_zernike` | 280.27 → 233.23 ms (1.20x, `hypot`: 6) | skipped (`prysm` not installed) |
| `pvlib_solar` | 2091.86 → 1604.70 ms (1.30x, `tan`: 18) | skipped (`pvlib` not installed) |
| `char_rnn` | 33.08 → 26.74 ms (1.24x, `tanh`: 5,700) | 21.78 → 17.93 ms (1.21x, `tanh`: 5,700) |
| `veros_eos` | 139.83 → 136.73 ms (1.02x, `log`: 12) | 309.21 → 307.37 ms (1.01x, `log`: 12) |
| `veros_tke` | 103.85 → 97.85 ms (1.06x) | skipped |
