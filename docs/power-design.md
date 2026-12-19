# Clean-room inexact float64 `np.power` (`x**k` and `x**y`)

`np.power` and `**` account for 336 ms across four of the ten programs in [lazy-codebases-findings.md](lazy-codebases-findings.md):

- `pvlib_solar`: 158 ms (`x**3`, `x**4`, and small integer exponents up to 10).
- `astropy_models`: 84 ms (`z**(1/n)`, `x**-alpha`).
- `skimage_delta_e`: 57 ms (`x**2.4`, `x**7`).
- `prysm_zernike`: 37 ms (`r**m`).

[lazy-inexact-design.md](lazy-inexact-design.md) measured two problems with using a platform vector `pow` directly:

- On Linux x86-64, glibc's vector `pow` was slower than scalar `pow` on Astropy's fractional exponents (6.23 ns vs 4.94 ns per element).
- Repeated float64 multiplication for `x**k` is fast (0.56 ns per element) but rounds once per product, reaching 5 ULP of error at `k = 10`.

This document specifies two clean-room, table-and-polynomial leaf assembly kernels under `hotkernels.install(inexact=True)` on ARM64 NEON and x86-64 AVX2+FMA:

1. `pow_int_inexact_f64(const double *x, double *out, size_t n, int64_t k)` for exact scalar integer exponents `k` in `[-16, -2] ∪ [2, 16]`.
2. `pow_inexact_f64(const double *x, const double *y, double *out, size_t n)` for general float64 `x**y`.

Both kernels make zero external calls, use only MIT-licensed code written for this repository, keep results within 1 ULP of exact (`tolerance_ulp = 1` in `spec.py` and `hooks.py`), support in-place aliasing (`out == x`), and match NumPy's IEEE-754 special values and floating-point flags [[1]](#ref-1).

## Why two kernels

Integer exponents and general exponents have different cost and precision profiles.

- For `x**k` with a small integer `k` such as `x**3` or `x**7`, double-double binary exponentiation using fused multiply-add (FMA) needs no table, no `log2`, and no `exp2`. It takes only a few cycles per element while keeping error below 1 ULP.
- For general `x**y` such as `x**2.4` or `np.power(x, y)`, a table-driven `exp2(y * log2(x))` pipeline avoids branching on `x > 0` in the vector loop and gives more than 60 bits of intermediate precision before the final rounding.

For example, `pvlib_solar` computes `airmass**3` and `airmass**4`, which take `pow_int_inexact_f64`. `skimage_delta_e` computes `x**2.4` and `astropy_models` computes `z**(1/n)` and `x**-alpha`, which take `pow_inexact_f64`.

## Kernel 1: `pow_int_inexact_f64`

Prototype:

```c
void pow_int_inexact_f64(const double *x, double *out, size_t n, int64_t k);
```

### Domain and fast-path guard

The binding calls `pow_int_inexact_f64` when the exponent is a scalar (`steps[1] == 0`), exact integer, and satisfies `2 <= |k| <= POW_INT_MAX_ABS_K` with `POW_INT_MAX_ABS_K = 16`. NumPy already has fast scalar paths for `k` in `{-1.0, 0.0, 0.5, 1.0}`, so the binding leaves those four exponents to NumPy.

In the vector loop, each lane checks the unsigned magnitude bits of `x` against a per-`|k|` safe interval `[lo_bits, hi_bits]`:

- `hi_exp = floor(800 / |k|)`
- `lo_exp = -hi_exp`

For example, for `|k| = 3`, the safe interval is `[2^-266, 2^266]`. Every intermediate product and square in binary exponentiation stays well inside normal float64 range, so no lane overflows, underflows, or forms a subnormal in the vector loop.

### Double-double arithmetic

A double-double number represents a value as an unevaluated sum `hi + lo` with about 106 bits of precision [[2]](#ref-2). Using hardware FMA, an exact product `TwoProd(a, b) = (p, e)` takes two instructions:

- `p = a * b`
- `e = fma(a, b, -p)`

The double-double multiply `(a_hi, a_lo) * (b_hi, b_lo)` simplifies to:

- `p_hi = a_hi * b_hi`
- `p_lo = fma(a_hi, b_hi, -p_hi) + a_hi * b_lo + a_lo * b_hi`

Binary exponentiation squares the base and multiplies into the accumulator for each set bit of `|k|`. For `k = 2`, the fast path computes a single `fmul` (`x * x`), which is exact to 0.5 ULP. For `|k| >= 3`, the double-double loop runs at most four squarings (for `|k| = 16`).

When `k < 0`, the kernel takes the double-double reciprocal of the positive power `(r_hi, r_lo)`:

- `inv_hi = 1.0 / r_hi`
- `err = fma(-r_hi, inv_hi, 1.0) - r_lo * inv_hi`
- `out = inv_hi + inv_hi * err`

The final result is rounded to float64 with `p_hi + p_lo` (or `out` for `k < 0`). Because intermediate precision is about 106 bits, the maximum error across `|k| <= 16` stays well under 0.51 ULP from exact.

### Scalar fallback

Any lane outside `[lo_bits, hi_bits]` (including `±0.0`, `±inf`, NaNs, subnormals, and values that overflow or underflow) goes to the scalar fallback:

- `NaN`: return `x + x` to quiet signaling NaNs with `FE_INVALID` and preserve quiet NaN payloads.
- `±0.0`: return `±0.0` for positive odd `k`, `+0.0` for positive even `k`, `±inf` with `FE_DIVBYZERO` for negative odd `k`, and `+inf` with `FE_DIVBYZERO` for negative even `k`.
- `±inf`: return `±inf` for positive odd `k`, `+inf` for positive even `k`, `±0.0` for negative odd `k`, and `+0.0` for negative even `k`.
- Finite nonzero `x`: normalize `|x| = m * 2^e` with `m in [1, 2)`, run double-double binary exponentiation on `m` (and DD reciprocal when `k < 0`), compute the total binary exponent `E = k * e`, check overflow/underflow limits, and scale with split normal powers of two `2^s1 * 2^s2` so subnormal rounding and IEEE-754 `FE_OVERFLOW`/`FE_UNDERFLOW` flags match the platform. Reapply the negative sign when `x < 0` and `k` is odd.

## Kernel 2: `pow_inexact_f64`

Prototype:

```c
void pow_inexact_f64(const double *x, const double *y, double *out, size_t n);
```

### Vector fast path domain

The vector fast path handles finite lanes where:

- `x` is normal and strictly positive (`0x0010000000000000 <= bits(x) < 0x7ff0000000000000`), and
- `|y| < 2^30` (`bits(|y|) < 0x41d0000000000000`).

Before evaluating `exp2`, the vector path also checks the computed `t = y * log2(x)` against `[-1020.0, 1020.0]`. Any lane that fails either check goes to the scalar fallback.

### Table-driven `log2(x)`

Following Tang's table-driven approach for IEEE-754 logarithms [[3]](#ref-3), each positive normal `x` is decomposed as `x = m * 2^e` with `m in [1, 2)` and unbiased exponent `e in [-1022, 1023]`.

The top 7 fraction bits of `m` form an index `i` in `0..127` into a 128-entry read-only table centered at `c_i = 1 + i / 128`. (For rounding to the nearest bin, `(bits(m) + 2^44) >> 45` handles the midpoint; `i = 128` wraps to `c = 2.0` by incrementing `e` and setting `i = 0`.) Three float64 constants are stored per bin:

- `TBL_INV_C[i] = float64(1 / c_i)`
- `TBL_LOG_HI[i] = round(log2(c_i) * 2^41) / 2^41` (exact multiple of `2^-41`)
- `TBL_LOG_LO[i] = float64(log2(c_i) - TBL_LOG_HI[i])`

Because `c_i` has at most 8 significant bits, Sterbenz's lemma guarantees `u = m - c_i` is exact in float64. Computing `r = u / c_i` with a single `fma(m, inv_c, -1.0)` loses about 8 bits of precision and can produce large errors when `|y|` is large. Instead, the kernel computes `r` to double-double accuracy:

- `r_hi = u * inv_c`
- `r_lo = fma(-r_hi, c_i, u) * inv_c`

Because `|e| <= 1023` and `TBL_LOG_HI[i]` is rounded to multiples of `2^-41`, the sum `B_hi = e + TBL_LOG_HI[i]` is exact in float64 with no rounding error.

For `log2(1 + r)` on `|r| <= 2^-8`, the kernel evaluates a degree-9 minimax polynomial using split coefficients `C1_HI + C1_LO` for `1 / ln(2)` and `C2_HI + C2_LO` for `-1 / (2 ln(2))`, followed by 2-way Horner evaluation in `r^2` for `c3..c9`. Because `|t1_hi| >= |t2_hi|` holds across the reduced interval, the kernel combines the first two terms with `FastTwoSum(t1_hi, t2_hi)` before adding `t1_lo + t2_lo`:

- `L_hi + L_lo = (e + TBL_LOG_HI[i]) + (TBL_LOG_LO[i] + poly(r_hi, r_lo))`

On ARM64, the main loop `Lquad` processes four elements per iteration as two independent 2-lane NEON vectors with NEON domain checks and decomposition to saturate four NEON pipes. On x86-64, the main loop processes four elements per AVX2 vector and gathers `TBL_INV_C`, `TBL_LOG_HI`, and `TBL_LOG_LO` from the 3 KB L1-resident table with `vgatherqpd`.

The resulting pair `(L_hi, L_lo)` approximates `log2(x)` to more than 65 bits even when `x` is close to `1.0` (where `e = 0` and `i = 0` give `TBL_LOG_HI[0] = TBL_LOG_LO[0] = 0`).

### Exact product and `exp2(t)`

Next, the kernel multiplies `y` by `(L_hi, L_lo)` using FMA `TwoProd`:

- `p_hi = y * L_hi`
- `p_err = fma(y, L_hi, -p_hi)`
- `p_lo = fma(y, L_lo, p_err)`

If `|p_hi| > 1020.0`, the lane falls back to the scalar path.

Following Tang's table-driven exponential design [[4]](#ref-4), the vector path reduces `t = p_hi + p_lo` to an integer `k = rint(p_hi)` and a fractional residual `f_hi + f_lo` in `[-0.5, 0.5]` using `TwoSum`:

- `f0 = p_hi - k`
- `f_hi = f0 + p_lo`
- `f_lo = (f0 - f_hi) + p_lo`

Using split `ln(2) = LN2_HI + LN2_LO`, the kernel computes `z = (f_hi * LN2_HI) + (f_hi * LN2_LO + f_lo * LN2_HI)` and evaluates a degree-14 minimax polynomial (2-way Horner in `z^2`) for `e^z` on `[-ln(2)/2, ln(2)/2]`, reconstructed as `FastTwoSum(1.0, z_hi) + z_lo + z^2 * ep`. Because `|k| <= 1020`, scaling by `2^k` is a single shift `((k + 1023) << 52)` and float64 multiply.

For example, `x = 0.5` and `y = 2.4` yields `e = -1`, `i = 0`, `L_hi = -1.0`, `p_hi = -2.4`, `k = -2`, `f_hi = -0.4`, and `2^-2 * 2^-0.4 = 0.18946457081379978`.

### Scalar fallback, special values, and platform `sNaN` divergence

The scalar fallback handles `NaN`, `±inf`, `±0.0`, subnormal `x` (normalized by multiplying by `2^54`), negative `x`, and overflow/underflow/subnormal results.

Two ordering rules prevent subtle bugs:

1. **Negative base and `|x| == 1.0`:** For `x < 0`, the kernel checks whether `y` is an integer (`trunc(y) == y`). Non-integer finite `y` returns `NaN` with `FE_INVALID`. For integer `y`, the kernel determines parity (`odd = (y is odd)`), sets `sign_out = odd ? -0.0 : +0.0`, and replaces `x` with `|x|`. Immediately after that, it checks `x == 1.0` and returns `sign_out | 1.0` (note: for `(-1)**inf` and `(-1)**(-inf)`, NumPy returns `+1.0` with no flag, handled before finite `x`).
2. **Huge `|y|` before `y * L_hi`:** After handling `x == 1.0`, the scalar path checks `|y| > 2^64` before multiplying `y * L_hi`. For example, `pow(1e300, -1e308)` immediately returns `+0.0` with `FE_UNDERFLOW` and does not trigger a spurious `FE_OVERFLOW` from an intermediate multiply.

The two platforms disagree on signaling NaNs in two IEEE-754 special cases (verified with NumPy 2.5.5):

| Call | macOS ARM64 (Apple libm) | Linux x86-64 (glibc 2.43) |
|---|---|---|
| `np.power(sNaN, 0.0)` | `1.0`, no flag | `qNaN`, `FE_INVALID` |
| `np.power(1.0, sNaN)` | `1.0`, no flag | `qNaN`, `FE_INVALID` |
| `np.power(qNaN, 0.0)` | `1.0`, no flag | `1.0`, no flag |
| `np.power(1.0, qNaN)` | `1.0`, no flag | `1.0`, no flag |

Each architecture's scalar fallback matches its platform's rule:

- ARM64 checks `y == ±0.0 -> 1.0` and `x == +1.0 -> 1.0` before checking `isNaN(x) || isNaN(y)`.
- x86-64 checks `is_sNaN(x) || is_sNaN(y)` first (returning `x + y` with `FE_INVALID`), then `y == ±0.0 -> 1.0` and `x == +1.0 -> 1.0`, and finally quiet NaNs.

For subnormal outputs on `x86-64` vs `ARM64`, the scalar fallback uses split-exponent scaling `2^s1 * 2^s2` so the final rounding multiply raises `FE_UNDERFLOW` on x86-64 when the result is subnormal and matches the platform's exact rounding.

## Binding dispatch (`hook_loop.c` and `hooks.py`)

A single inner-loop hook `loop.power.f64` replaces NumPy's `dd->d` loop for `np.power` only under `hotkernels.install(inexact=True)`. Default `install()` does not apply it.

When called with `n > 0`, `out_step != 0`, and each input either equal to `out` (same pointer and step) or disjoint from `out`:

1. If `steps[1] == 0` (scalar exponent `y_val`):
   - Check finiteness in integer bits first: `(y_bits & 0x7ff0000000000000) != 0x7ff0000000000000`. Ordered float comparisons on `NaN` emit `comisd` on x86-64 and raise a spurious `FE_INVALID` warning (`RuntimeWarning: invalid value encountered in power`).
   - If `y_val` is finite and equal to `0.0`, `1.0`, `-1.0`, or `0.5`, leave the call to NumPy's scalar fast path.
   - Else if `y_val` is finite, `-16 <= y_val <= 16`, and `trunc(y_val) == y_val`, call `pow_int_inexact_f64` directly (contiguous `x` and `out`) or via 256-element stack gather/scatter blocks (`pow_int_blocks`), and count `pow_int_inexact_f64`. Note that Python's `x ** 2` operator dispatches to `np.square`, not `np.power`; `np.power(x, 2)` takes `loop.power.f64`.
   - Else fill one 256-element `y_block` with `y_val`, call `pow_inexact_f64` per block (`pow_scalar_blocks`), and count `pow_inexact_f64`.
2. Else (array exponent `steps[1] != 0`):
   - Call `pow_inexact_f64` directly (all contiguous) or via `arctan2_blocks(..., pow_inexact_f64)`, and count `pow_inexact_f64`.

Calls with `n == 0`, `out_step == 0` (such as `np.power.reduce`), or partial overlap fall back to NumPy.

## Verification and benchmarks plan

1. **Exhaustive Python simulation:** verify both algorithms against 60-digit `Decimal` and `np.power` on at least 500,000 adversarial inputs (bin boundaries, near-1 with huge `y`, subnormals, overflows, underflows, negative bases, special values). Require `< 0.55 ULP` from exact and `<= 1 ULP` from `np.power`.
2. **Judge suites (`uv run judge check` and `uv run judge run`):** check both kernels on ARM64 (Apple M1 Pro) and x86-64 (Intel Core i5-14600KF via SSH `sofeikov@100.68.165.35`) with `tolerance_ulp = 1`, `alias="x"`, value classes (`bits`, `spread`, `near_one`, `integers`, `boundaries`), and distributions (`positive`, `signed`, `skimage`, `astropy`, `general`).
3. **Delivery checks:** add full edge sweeps in `delivery/cases.py`, update `delivery/copies.py`, `delivery/check.py`, `delivery/timing.py`, docs, and `router.js`. Pass `uv run delivery check`, `uv run delivery copies`, and `uv run docsite build`.
4. **Native timings:** measure single-call speedups with `delivery time` and whole-program impact with `fusion_time --size large --inexact` on `pvlib_solar`, `skimage_delta_e`, `prysm_zernike`, and `astropy_models` on both architectures.

## Native measurements

All measurements below ran on native hardware with NumPy 2.5.5: Apple M1 Pro (ARM64, macOS, Python 3.13.12) and Intel Core i5-14600KF (x86-64, Linux, Python 3.14).

### Judge runs (1,048,576 elements)

`pow_int_inexact_f64` passed 173,270 cases on both architectures.

| Case (1M) | M1 Pro (load 78.81→52.62) | i5-14600KF (load 1.86→1.29) |
|---|---|---|
| `positive` `k = 3` | 1.31 vs 7.98 ms (**6.13x** vs NumPy, 6.28x vs C) | 573.1 µs vs 7.06 ms (**12.3x** vs NumPy, 12.1x vs C) |
| `positive` `k = 7` | 2.18 vs 8.13 ms (**3.74x** vs NumPy, 3.82x vs C) | 918.9 µs vs 7.01 ms (**7.68x** vs NumPy, 7.61x vs C) |
| `positive` `k = -3` | 1.51 vs 8.99 ms (**5.96x** vs NumPy, 5.96x vs C) | 657.3 µs vs 7.05 ms (**10.3x** vs NumPy, 10.2x vs C) |
| `signed` `k = 3` | 1.31 vs 11.75 ms (**8.90x** vs NumPy, 8.92x vs C) | 569.0 µs vs 9.38 ms (**16.4x** vs NumPy, 16.5x vs C) |
| `signed` `k = 7` | 2.19 vs 11.62 ms (**5.35x** vs NumPy, 5.44x vs C) | 907.5 µs vs 9.36 ms (**10.3x** vs NumPy, 10.3x vs C) |
| `signed` `k = -3` | 1.54 vs 12.60 ms (**8.20x** vs NumPy, 8.29x vs C) | 655.3 µs vs 9.40 ms (**14.3x** vs NumPy, 14.4x vs C) |
| Overall | **7.57x** vs NumPy / **5.98x** vs C (close: 1.00x) | **14.4x** vs NumPy / **11.2x** vs C (close: 1.01x) |

`pow_inexact_f64` passed 102,115 cases on both architectures.

| Case (1M) | M1 Pro (load 57.34→50.36) | i5-14600KF (load 2.94→1.66) |
|---|---|---|
| `skimage` | 6.69 vs 8.09 ms (**1.21x** vs NumPy, 1.26x vs C) | 3.49 vs 7.09 ms (**2.04x** vs NumPy, 2.05x vs C; 2.27x at 16M) |
| `astropy` | 6.58 vs 10.53 ms (**1.60x** vs NumPy, 1.60x vs C) | 3.30 vs 7.02 ms (**2.11x** vs NumPy, 2.13x vs C; 2.28x at 16M) |
| `general` | 6.61 vs 12.05 ms (**1.84x** vs NumPy, 1.80x vs C) | 3.32 vs 6.99 ms (**2.07x** vs NumPy, 2.08x vs C; 2.27x at 16M) |
| Overall | **1.79x** vs NumPy / **1.48x** vs C (close: 1.00x) | **2.53x** vs NumPy / **2.13x** vs C (close: 0.97x) |

Upgrading `pow_inexact_f64` from the first version (2-element `Lpair` on ARM64, serial Horner without `FastTwoSum` on both) improved ARM64 overall speedup from 1.64x to 1.79x vs NumPy (1.35x to 1.48x vs C) and x86-64 overall speedup from 2.43x to 2.53x vs NumPy (2.06x to 2.13x vs C).

### Delivery checks and Python calls (`uv run delivery time --only power`)

`uv run delivery check` passed 728,642 cases on ARM64 (448,216 took, 0 failed) and 728,789 cases on x86-64 (414,198 took, 0 failed). In both runs, `power (inexact)` passed 4,042 cases (3,933 took, 0 failed).

| Call | Size | M1 Pro (load 34.3) | i5-14600KF (load 10.16) |
|---|---|---|---|
| `x ** 3` | 16 | 186 vs 654 ns (**3.51x**) | 129 vs 499 ns (**3.86x**) |
| `x ** 3` | 4,096 | 5.26 vs 31.6 µs (**6.02x**) | 2.13 vs 27.8 µs (**13.06x**) |
| `x ** 3` | 1,048,576 | 1.28 vs 7.96 ms (**6.23x**) | 522 µs vs 6.98 ms (**13.37x**) |
| `x ** 7` | 16 | 197 vs 661 ns (**3.36x**) | 132 vs 498 ns (**3.77x**) |
| `x ** 7` | 4,096 | 8.66 vs 31.6 µs (**3.65x**) | 3.48 vs 27.8 µs (**7.98x**) |
| `x ** 7` | 1,048,576 | 2.16 vs 8.02 ms (**3.71x**) | 1.57 vs 9.21 ms (**5.88x**) |
| `x ** 2.4` | 16 | 264 vs 536 ns (**2.03x**) | 172 vs 421 ns (**2.45x**) |
| `x ** 2.4` | 4,096 | 25.6 vs 31.4 µs (**1.23x**) | 12.9 vs 27.6 µs (**2.15x**) |
| `x ** 2.4` | 1,048,576 | 6.50 vs 8.02 ms (**1.23x**) | 4.68 vs 8.11 ms (**1.73x**) |
| `np.power(x, y)` | 16 | 221 vs 373 ns (**1.69x**) | 135 vs 277 ns (**2.06x**) |
| `np.power(x, y)` | 4,096 | 26.6 vs 39.6 µs (**1.49x**) | 12.8 vs 27.5 µs (**2.15x**) |
| `np.power(x, y)` | 1,048,576 | 6.58 vs 10.4 ms (**1.58x**) | 5.14 vs 7.13 ms (**1.39x**) |

The M1 Pro timings were taken on a busy machine (load averages listed above), and the i5-14600KF `delivery time` run had load 10.16; treat large-size figures there as rough.

### Whole-program impact (`fusion_time --size large --inexact --no-replay`)

Ran with `--group apps --group codebases` (system allocator on M1 Pro; `--memory default` with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 6` on i5-14600KF). All four programs matched `fused == eager` bit-for-bit on both architectures.

| Program | M1 Pro: NumPy | Installed | Lazy | Fused (vs NumPy / vs inst) |
|---|---|---|---|---|
| `pvlib_solar` | 2,096.64 ms | 1,626.28 ms (**1.29x**) | 1,601.14 ms | 1,494.96 ms (**1.40x** / 1.09x) |
| `skimage_delta_e` | 289.01 ms | 180.53 ms (**1.60x**) | 180.79 ms | 170.64 ms (**1.69x** / 1.06x) |
| `prysm_zernike` | 279.71 ms | 232.61 ms (**1.20x**) | 200.11 ms | 203.04 ms (**1.38x** / 1.15x) |
| `astropy_models` | 153.51 ms | 114.42 ms (**1.34x**) | 114.10 ms | 109.93 ms (**1.40x** / 1.04x) |

| Program | i5-14600KF: NumPy | Installed | Lazy | Fused (vs NumPy / vs inst) |
|---|---|---|---|---|
| `pvlib_solar` | 2,902.71 ms | 1,692.98 ms (**1.71x**) | 1,344.40 ms | 1,207.83 ms (**2.40x** / 1.40x) |
| `skimage_delta_e` | 425.84 ms | 270.90 ms (**1.57x**) | 237.47 ms | 200.62 ms (**2.12x** / 1.35x) |
| `prysm_zernike` | 423.71 ms | 360.69 ms (**1.17x**) | 292.93 ms | 246.02 ms (**1.72x** / 1.47x) |
| `astropy_models` | 215.83 ms | 178.82 ms (**1.21x**) | 138.52 ms | 98.75 ms (**2.19x** / 1.81x) |

### What changed in the building

- **Safe magnitude bound:** Changed from `floor(960 / |k|)` to `floor(800 / |k|)` for extra headroom on intermediate double-double squares.
- **Polynomials and error-free sum:** Upgraded `log2(1 + r)` to degree-9 with 2-way Horner in `r^2` and `FastTwoSum(t1_hi, t2_hi)`, used `TwoSum(f0, p_lo)` in fractional reduction, and upgraded `exp(z)` to degree-14 with 2-way Horner in `z^2` to eliminate 2-ULP cases.
- **Integer finiteness guard:** Added `(y_bits & 0x7ff0000000000000) != 0x7ff0000000000000` in `loop_power_f64` before ordered float comparisons so scalar `NaN` does not emit `FE_INVALID` on x86-64.
- **Python `x ** 2` dispatch:** NumPy sends `x ** 2` to `np.square`, not `np.power`; only `np.power(x, 2)` takes `loop.power.f64`.

## References

<a id="ref-1"></a>1. IEEE (2019). *IEEE Standard for Floating-Point Arithmetic*. IEEE Std 754-2019. <https://doi.org/10.1109/IEEESTD.2019.8766229>. Defines special values, rounding, and floating-point exception flags for `pow`.

<a id="ref-2"></a>2. T. J. Dekker (1971). *A floating-point technique for extending the available precision*. Numerische Mathematik 18(3), pp. 224-242. <https://doi.org/10.1007/BF01397083>. Introduces double-double arithmetic for exact products and extended-precision sums.

<a id="ref-3"></a>3. Ping-Tak Peter Tang (1990). *Table-driven implementation of the logarithm function in IEEE floating-point arithmetic*. ACM Transactions on Mathematical Software 16(4), pp. 378-400. <https://doi.org/10.1145/98267.98294>. Gives the table-centered `log` reduction with exact subtraction `m - c_i`.

<a id="ref-4"></a>4. Ping-Tak Peter Tang (1989). *Table-driven implementation of the exponential function in IEEE floating-point arithmetic*. ACM Transactions on Mathematical Software 15(2), pp. 144-157. <https://doi.org/10.1145/63522.214389>. Gives the reduced-argument exponential reconstruction and scaling strategy.

<a id="ref-5"></a>5. Y. Hida, X. S. Li, D. H. Bailey (2001). *Algorithms for quad-double precision floating point arithmetic*. Proceedings 15th IEEE Symposium on Computer Arithmetic (ARITH-15), pp. 155-162. <https://doi.org/10.1109/ARITH.2001.930115>. Documents error-free FMA-based double-double building blocks.
