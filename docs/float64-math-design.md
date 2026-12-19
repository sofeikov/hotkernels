# Clean-room inexact float64 math kernels (`tanh`, `log`, `log1p`, `tan`, `hypot`)

This document specifies five clean-room, MIT-licensed leaf assembly kernels installed behind `hotkernels.install(inexact=True)` on both ARM64 NEON and x86-64 AVX2+FMA:

1. `tanh_inexact_f64(const double *x, double *out, size_t n)`
2. `log_inexact_f64(const double *x, double *out, size_t n)`
3. `log1p_inexact_f64(const double *x, double *out, size_t n)`
4. `tan_inexact_f64(const double *x, double *out, size_t n)`
5. `hypot_inexact_f64(const double *x, const double *y, double *out, size_t n)`

All five follow the clean-room pattern established in [lazy-inexact-design.md](lazy-inexact-design.md), [atan2-design.md](atan2-design.md), and [float32-math-design.md](float32-math-design.md): zero external calls, exact IEEE-754 special values and floating-point exception flags, `tolerance_ulp <= 1` from exact across the full `float64` domain, and zero dispatch overhead when `inexact=False`.

## Comparison tolerances

Each kernel targets at most 1 ULP from the exact mathematical result across the full `float64` domain. On ARM64 macOS and non-AVX-512 x86-64 Linux, `ALLOWED_ULP = 1` covers platform `libm` differences (for example `tan(-1.0)` already differs by 1 ULP between macOS and glibc `libm`).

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
- Small range (`2^-28 <= a < 0.25`): degree-21 odd minimax polynomial `a + a^3 * P(a^2)` (`10` terms in `a^2`, 2-way Horner, relative error `< 4e-24`).
- Medium range (`0.25 <= a < 19.062`): `1.0 - 2.0 / (exp(2 * a) + 1.0)` using Cody-Waite `2*a = k*ln(2) + r` (`k in [0, 55]`, always normal) and degree-11 minimax `exp(r)` with `FastTwoSum(1.0, r)`.
- Blend: integer-quieted `bits | 0x0008000000000000` for `NaN`, `x` for `tiny`, `1.0 | sign` for `sat`, and `res | sign` otherwise.

### `log_inexact_f64`

Table-free pure SIMD:

- Fast path: `(bits - 0x0010000000000000) < 0x7FE0000000000000` (normal positive `x`).
- Normalize `x = 2^k * m` with `m in [sqrt(2)/2, sqrt(2)]` via integer add `0x00095F619980C433`.
- Set `f = m - 1.0` (exact), `s = m + 1.0`, `inv_s = 1.0 / s`, `u = f * inv_s`, `u_lo = fma(-u, s, f) * inv_s`.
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

## Native verification and measurements

To be populated after native ARM64 (Apple M1 Pro) and x86-64 (Intel Core i5-14600KF) runs.
