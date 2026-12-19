# 32-bit parity for sort/argsort, median/quantile, unique, and weighted bincount

This design adds 32-bit algorithmic parity for stable `argsort`/`sort`/`lexsort`, `median`/`quantile`/`percentile`, and `unique`, plus wide-range integer `unique` and weighted `np.bincount` with `float64` weights. All paths match NumPy bit for bit on both ARM64 (macOS) and x86-64 (Linux).

## Scope

Four exact gaps are covered:

1. **32-bit radix `argsort`, `sort`, and `lexsort`** on `float32`, `int32`, and `uint32` via three new C kernels: `argsort_f32`, `argsort_i32`, and `argsort_u32`.
2. **`float32` `np.median`, `np.quantile`, and `np.percentile`** via three new builtin loops in `hook_function.c`: `median_f32`, `quantile_f32`, and `percentile_f32`.
3. **`np.unique` on `int32` labels and wide-range integer arrays** via three new C kernels (`unique_i32`, `unique_counts_i32`, `unique_inverse_i32`) and two new builtin loops (`unique_radix_i64`, `unique_radix_i32`).
4. **Weighted `np.bincount(x, weights=w)`** for `float64` weights on `int64`, `int32`, `int16`, and `uint8` indices via four new builtin loops (`bincount_weights_i64`, `bincount_weights_i32`, `bincount_weights_i16`, `bincount_weights_u8`).

## 1. 32-bit radix `argsort`, `sort`, and `lexsort`

The existing 64-bit kernels (`argsort_f64`, `argsort_i64`, `argsort_u64`) reuse the LSD radix-sort architecture from [sort-design.md](sort-design.md). The 32-bit kernels use the same algorithm with one major simplification: no element ever needs a pair pass.

- **Key mapping (`uint32_t`).**
  - `uint32`: the value itself.
  - `int32`: `v ^ 0x80000000u`.
  - `float32`: for sign `0x80000000u`, infinity `0x7f800000u`, and magnitude `m = bits & ~sign`: return `~0u` when `m > infinity` (all NaNs share one key and sort last), `sign - m` when negative, and `sign + m` when non-negative. Both `-0.0f` and `+0.0f` map to `0x80000000u`, preserving stability across zeros and NaNs.
- **No pair pass.** For `n < 2^26`, the element index fits in `b <= 26` bits. A 32-bit key window has width `w <= 32`. Because `w + b <= 58 <= 64`, every `(remaining_key, index)` fits in a single 64-bit word on every pass.
- **Memory and passes.**
  - Scratch capacity drops from `3n` to `2n` `int64_t` words (`capacity=Times(2)`, `scratch=True`).
  - Only the differing bit window `[lo, lo + w)` is sorted.
  - Target digit width is `11` bits for `n >= 2048` (at most 3 passes) and `8` bits below `2048` (at most 4 passes).
  - Stack histogram counts take `4 * 2048 * 4 = 32 KB` (down from 112 KB for 64-bit).
  - Arrays of `16` elements or fewer use insertion sort.
  - A constant digit pass is skipped. The last live pass writes `int64_t` indices straight into `out[0..n)`.
- **Example.** A 1,000,000-element `float32` array has `b = 20` index bits and `w = 32` key bits (`w + b = 52 <= 64`). It takes three 11-bit/11-bit/10-bit passes in two `8 MB` buffers.
- **Binding.**
  - `hk_sort_keys` adds `HK_KEYS_F32`, `HK_KEYS_I32`, and `HK_KEYS_U32`.
  - `method.argsort` serves stable kinds (`kind='stable'`, `kind='mergesort'`, `stable=True`) on both architectures, and the default kind on ARM64 only (when no two elements are equal, matching `argsort_default_taken`).
  - `function.sort` and `method.sort` serve 1D stable sorts of `float32`, `int32`, and `uint32`.
  - `hook_slot.c` adds three type-slot hooks for `np.lexsort`: `slot.argsort.f32`, `slot.argsort.i32`, and `slot.argsort.u32`.
  - In `hk_lexsort_key`, when `tosort` is not the identity, `tosort` is copied into `(npy_intp *)(out + n)` before reading back `before[order[k]]`, which fits in the existing `2n`-word scratch buffer without extra allocation.
  - All three kernels ship as naive C on both architectures, matching the 64-bit `argsort` kernels.

## 2. `float32` `np.median`, `np.quantile`, and `np.percentile`

The `float64` bit-radix selection from [median-large-design.md](median-large-design.md) and [quantile-design.md](quantile-design.md) extends cleanly to `float32` using `uint32_t` keys.

- **Keys and vector scans.**
  - Unsigned key for `bits`: `bits ^ ((uint32_t)((int32_t)bits >> 31) | 0x80000000u)`.
  - Signed key for SIMD range/order scans: `bits ^ ((bits >> 31) & 0x7fffffff)`.
  - Vector lanes double compared to `float64`: 4 lanes per 128-bit NEON vector on ARM64, 8 lanes per 256-bit AVX2 vector on x86-64.
  - A 32-bit key has at most 3 rounds of 11-bit digits. Counters use the same 8-way 2,048-bin table (64 KB).
  - Stack insertion sort threshold stays `MEDIAN_F64_SORT_MAX_N = 48`. Ordered-sample band path stays `MEDIAN_BAND_MIN_N = 2048`.
- **Exact `median_f32` arithmetic.**
  - Odd `n`: return `middle[0]` as `np.float32`.
  - Even `n`: compute `sum = middle[0] + middle[1]` and `median = sum / 2.0f` in `float32`. Decline to NumPy on `NaN`, overflow from finite inputs, or underflow where `fabsf(median) <= FLT_MIN && median * 2.0f != sum`.
  - Decline when `median == 0.0f` and the array contains `-0.0f`.
  - Clear floating-point flags with `hk_clear_float_flags()`.
- **Exact `quantile_f32` and `percentile_f32` promotion and rounding.**
  NumPy 2.3–2.5 uses `weak_q = type(q) in (int, float)` and computes `diff_b_a = b - a` in `float32` even when `q` is `float64`. Four cases match NumPy bit for bit:
  1. `q.whole` (Python `int` `0`/`1`, or list/tuple of them, for `np.quantile` only): no interpolation, returns `np.float32`.
  2. `q.weak_q` (Python `float` or `int` scalar): `virtual_index` and `gamma` computed in `double`; `diff`, `t_f = (float)t`, `rest_f = (float)(1.0 - t)`, and `_lerp` computed in `float32` with `where=(t >= 0.5)` evaluated in `double`. Declines if narrowing `t` or `1.0 - t` to `float32` overflows or underflows. Returns `np.float32`.
  3. `q.q_is_f32` (`np.float32` scalar, or 0D/1D C-contiguous `float32` array, requiring `n - 1 <= 2^24` so `(float)(n - 1)` is exact): `val = percent ? q / 100.0f : q`, `virtual_index = (float)(n - 1) * val`, `previous = (virtual_index >= (float)(n - 1)) ? -1.0f : floorf(virtual_index)`, `gamma = (float)((double)virtual_index - (double)previous)`. `_lerp` runs in `float32`. Returns `np.float32`.
  4. `float64` `q` and not `weak_q` (`np.float64`, `float64` array, list/tuple of floats, or `np.percentile` with list/tuple of ints): compute `diff_f32 = b - a` in `float32` (declining on `float32` overflow/invalid), then promote `a`, `b`, and `diff_f32` to `double` and run `_lerp` in `float64`. Returns `np.float64`.
- **Example.** For `a = np.array([1.0, 1.0 + 2**-22], dtype=np.float32)`, `np.quantile(a, 0.3)` returns `np.float32(1.0000001)` (`weak_q=True`), while `np.quantile(a, np.float64(0.3))` returns `np.float64(1.0000000715255737)`.
- All guards decline cleanly on NaNs, reporting arithmetic flags, and zero neighbours when both `-0.0f` and `+0.0f` are present.

## 3. `np.unique` on `int32` labels and wide-range integer arrays

### 3a. Narrow `int32` labels
Three new C kernels mirror the `int64` kernels from [unique-design.md](unique-design.md):

- `size_t unique_i32(const int32_t *x, int32_t *out, size_t n, int64_t lo, size_t span)` (`scratch=True`, `lo + span - 1 <= INT32_MAX`).
- `void unique_counts_i32(const int32_t *x, int64_t *counts, size_t n, int64_t lo, size_t span)`.
- `void unique_inverse_i32(const int32_t *x, const int64_t *table, int64_t *out, size_t n, int64_t lo, size_t span)`.

The binding scans `x` with a SIMD `int32_t` min/max (`unique_range_i32`). When `span <= max(n, 256)`, the narrow kernels run exactly as the `int64` ones do. Output `values` keep dtype `int32`; `index`, `inverse`, and `counts` use `np.intp` (`int64`).

### 3b. Wide-range `int64` and `int32` radix deduplication
When `span > max(n, 256)` and `256 <= n < 2^26`, NumPy falls back to `_unique_hash` (plain) or `timsort` (with flags). At `n = 1,000,000` uniform integers, NumPy takes 139–163 ms for plain `np.unique`, 65–113 ms for `return_index=True`, and 26–74 ms for `return_inverse=True`.

Two builtin loops (`unique_radix_i64` and `unique_radix_i32`) serve this path on a copy made under the GIL (so concurrent writers cannot cause out-of-bounds accesses):

- **When `return_index=True` or `return_inverse=True`:** Always sort a copy with `argsort_i64`/`argsort_i32` and perform one linear run-deduplication pass. Stability of `argsort_*` guarantees `order[run_start]` is the exact first index of each distinct value.
- **When only plain `np.unique(x)` or `return_counts=True`:** Sort a 64-element evenly spaced sample (`x[j * (n / 64)]`, `j = 0..63`) and count its distinct values.
  - If fewer than `16` distinct values appear in the sample, decline to NumPy. Low-cardinality wide arrays (for example, 10 distinct 64-bit keys) hash in 1–6 ms in NumPy, which is faster than a full radix sort.
  - If `>= 16` distinct values appear, run a value-only LSD radix sort on unsigned keys (`v ^ sign_bit`, window `[lo, lo + w)`, 11-bit digits for `n >= 2048` and 8-bit below, skipping constant digits, two buffers of `n` elements) and linearly deduplicate (counting run lengths if `return_counts=True`).
- **Example.** A 1,000,000-element array of uniform `int32` values in `[-10^9, 10^9)` fails the narrow-range check, yields ~64 distinct values in the 64-element sample, sorts in 3 passes over 4 MB buffers, and deduplicates in one linear pass.

### 3c. Evaluation of `float64` `np.unique`
Baseline measurements at `n = 1,000,000` elements:

| Array | Platform | Plain `np.unique` | `return_counts` | `return_inverse` | `return_index` |
|---|---|---|---|---|---|
| `float64` 10 vals | ARM64 M1 Pro | 7.42 ms | 7.61 ms | 35.28 ms | 52.63 ms |
| `float64` normal | ARM64 M1 Pro | 37.25 ms | 38.43 ms | 91.16 ms | 124.48 ms |
| `float64` 10 vals | x86-64 i5-14600KF | 1.59 ms | 1.65 ms | 9.41 ms | 28.71 ms |
| `float64` normal | x86-64 i5-14600KF | 6.58 ms | 8.51 ms | 28.95 ms | 73.45 ms |

Plain and `return_counts=True` `float64` stay with NumPy: on x86-64 NumPy already uses `x86-simd-sort` (1.6–6.6 ms), which matches or beats a 64-bit radix sort, and `float64` deduplication requires preserving the first NaN bit pattern and signed zero encountered in input order. Meanwhile, `return_index=True` and `return_inverse=True` on `float64` (and now `float32`) already call `method.argsort` (`argsort_f64`/`argsort_f32`) inside NumPy's `_unique1d`.

## 4. Weighted `np.bincount(x, weights=w, minlength=m)`

Four new builtin loops (`bincount_weights_i64`, `bincount_weights_i32`, `bincount_weights_i16`, `bincount_weights_u8`) serve `np.bincount(x, weights=w)` and `np.bincount(x, weights=w, minlength=m)` when:

- `x` is a plain 1D C-contiguous native-order `int64`, `int32`, `int16`, or `uint8` array with `n >= 1`.
- `w` is a plain 1D C-contiguous native-order `float64` array with `PyArray_SIZE(w) == PyArray_SIZE(x)`.
- `minlength` is absent or a Python `int >= 0`.
- A SIMD unsigned max scan of `x` finds no negative index and `bins = max(top + 1, minlength)` satisfies `bins <= max(BINCOUNT_FREE_BINS, n)` (and does not overflow `npy_intp`).

Execution:

- Allocate `result = PyArray_ZEROS(1, &bins, NPY_DOUBLE, 0)`. (For `n == 0`, NumPy returns `int64` zeros even when `weights` is `float64`, so empty arrays decline.)
- Release the GIL for `n >= HK_NOGIL_MIN_N` (8,192).
- Accumulate per bin in strict left-to-right `double` order, matching NumPy bit for bit:
  - When `bins == 1`, accumulate into a scalar register `double acc = 0.0` for elements with `idx == 0`.
  - Otherwise, unroll by 4 with `hk_any_*` reads and accumulate strictly in index order `0, 1, 2, 3`: `if ((uint64_t)idx < (uint64_t)bins) out[idx] += w;`. The unsigned bounds check keeps concurrent writes by another thread safe.
- Clear floating-point flags with `hk_clear_float_flags()`. NumPy's `arr_bincount` does not raise under `np.errstate` for `inf - inf` or overflow in weight sums.
- Because the result starts at `+0.0`, `0.0 + (-0.0) == +0.0`, matching NumPy's signed-zero output.
- **Example.** For `x = [0, 0, 0]` and `w = [1e16, 1.0, -1e16]`, strict left-to-right accumulation computes `((0.0 + 1e16) + 1.0) + (-1e16) == 0.0`, matching NumPy identically.

## Measured results

All numbers are native hardware timings with NumPy 2.5.5. ARM64 was measured on an Apple M1 Pro; x86-64 was measured on an Intel Core i5-14600KF pinned to core 0 (`taskset -c 0`).

### End-to-end Python timings (`n = 1,000,000`)

| Call | ARM64 NumPy | ARM64 hotkernels | ARM64 speedup | x86-64 NumPy | x86-64 hotkernels | x86-64 speedup |
|---|---:|---:|---:|---:|---:|---:|
| `np.argsort(f32, kind="stable")` | 115.92 ms | 4.14 ms | 27.97x | 67.17 ms | 8.50 ms | 7.90x |
| `np.argsort(f32)` (default, ties) | 84.70 ms | 89.45 ms | 0.95x | 18.85 ms | 18.82 ms | 1.00x |
| `np.sort(f32, kind="stable")` | 102.70 ms | 4.74 ms | 21.69x | 54.41 ms | 9.02 ms | 6.03x |
| `np.lexsort((f32,))` | 115.34 ms | 4.81 ms | 23.96x | 67.61 ms | 8.90 ms | 7.59x |
| `np.argsort(i32, kind="stable")` | 92.93 ms | 3.65 ms | 25.46x | 62.26 ms | 6.76 ms | 9.21x |
| `np.argsort(i32)` (default, ties) | 66.68 ms | 71.04 ms | 0.94x | 18.56 ms | 18.55 ms | 1.00x |
| `np.sort(i32, kind="stable")` | 50.93 ms | 4.12 ms | 12.35x | 48.54 ms | 7.24 ms | 6.71x |
| `np.lexsort((i32,))` | 93.30 ms | 4.12 ms | 22.67x | 62.20 ms | 7.25 ms | 8.58x |
| `np.argsort(u32, kind="stable")` | 93.44 ms | 3.47 ms | 26.96x | 62.07 ms | 6.80 ms | 9.13x |
| `np.argsort(u32)` (default, ties) | 65.52 ms | 70.61 ms | 0.93x | 18.73 ms | 18.75 ms | 1.00x |
| `np.sort(u32, kind="stable")` | 52.18 ms | 3.96 ms | 13.17x | 48.38 ms | 7.31 ms | 6.62x |
| `np.lexsort((u32,))` | 93.12 ms | 4.02 ms | 23.16x | 62.22 ms | 7.34 ms | 8.48x |
| `np.median(f32)` | 9.65 ms | 0.70 ms | 13.80x | 6.46 ms | 1.00 ms | 6.47x |
| `np.quantile(f32, deciles f64)` | 20.41 ms | 1.57 ms | 13.04x | 15.92 ms | 1.73 ms | 9.22x |
| `np.quantile(f32, deciles f32)` | 20.61 ms | 1.55 ms | 13.27x | 15.80 ms | 1.73 ms | 9.12x |
| `np.percentile(f32, 50)` | 10.11 ms | 0.69 ms | 14.60x | 8.37 ms | 1.00 ms | 8.34x |
| `np.percentile(f32, np.float32(50))` | 10.10 ms | 0.69 ms | 14.56x | 8.53 ms | 1.00 ms | 8.55x |
| `np.unique(i32, 10 vals)` | 4.43 ms | 0.28 ms | 15.92x | 5.17 ms | 0.24 ms | 21.26x |
| `np.unique(i32, 10 vals, return_counts=True)` | 2.25 ms | 0.49 ms | 4.57x | 0.83 ms | 0.37 ms | 2.26x |
| `np.unique(i32, 10 vals, return_inverse=True)` | 24.52 ms | 0.87 ms | 28.28x | 7.58 ms | 0.61 ms | 12.44x |
| `np.unique(i32, 10 vals, return_index=True)` | 64.02 ms | 0.49 ms | 130.17x | 22.89 ms | 0.36 ms | 62.86x |
| `np.unique(i32, wide uniform)` | 118.18 ms | 4.37 ms | 27.03x | 150.70 ms | 6.48 ms | 23.25x |
| `np.unique(i32, wide uniform, return_counts=True)` | 13.93 ms | 4.45 ms | 3.13x | 6.10 ms | 5.74 ms | 1.06x (NumPy) |
| `np.unique(i32, wide uniform, return_inverse=True)` | 70.71 ms | 6.64 ms | 10.64x | 25.80 ms | 13.61 ms | 1.90x |
| `np.unique(i32, wide uniform, return_index=True)` | 92.26 ms | 5.44 ms | 16.97x | 64.94 ms | 8.99 ms | 7.23x |
| `np.unique(i64, wide uniform)` | 146.08 ms | 10.32 ms | 14.16x | 169.75 ms | 15.06 ms | 11.27x |
| `np.unique(i64, wide uniform, return_counts=True)` | 29.27 ms | 10.37 ms | 2.82x | 12.38 ms | 12.50 ms | 0.99x (NumPy) |
| `np.unique(i64, wide uniform, return_inverse=True)` | 71.63 ms | 13.64 ms | 5.25x | 32.13 ms | 21.76 ms | 1.48x |
| `np.unique(i64, wide uniform, return_index=True)` | 101.89 ms | 12.18 ms | 8.36x | 67.46 ms | 16.94 ms | 3.98x |
| `np.unique(i64, wide 10k vals)` | 13.10 ms | 14.02 ms | 0.93x | 18.28 ms | 6.39 ms | 2.86x |
| `np.unique(i64, wide 10k vals, return_counts=True)` | 17.34 ms | 14.05 ms | 1.23x | 6.35 ms | 6.20 ms | 1.02x (NumPy) |
| `np.unique(i64, wide 10k vals, return_inverse=True)` | 58.26 ms | 17.22 ms | 3.38x | 30.06 ms | 10.96 ms | 2.74x |
| `np.unique(i64, wide 10k vals, return_index=True)` | 101.31 ms | 15.88 ms | 6.38x | 55.16 ms | 8.24 ms | 6.70x |
| `np.bincount(i64, bins=10, weights=f64)` | 2.27 ms | 0.78 ms | 2.92x | 0.72 ms | 0.46 ms | 1.56x |
| `np.bincount(i64, bins=200, weights=f64)` | 1.46 ms | 0.58 ms | 2.53x | 0.73 ms | 0.45 ms | 1.64x |
| `np.bincount(i64, bins=10000, weights=f64)` | 1.46 ms | 0.61 ms | 2.38x | 0.85 ms | 0.57 ms | 1.49x |
| `np.bincount(i32, bins=10, weights=f64)` | 2.41 ms | 0.69 ms | 3.49x | 0.98 ms | 0.38 ms | 2.59x |
| `np.bincount(i32, bins=200, weights=f64)` | 1.61 ms | 0.49 ms | 3.31x | 0.98 ms | 0.32 ms | 3.04x |
| `np.bincount(i32, bins=10000, weights=f64)` | 1.60 ms | 0.51 ms | 3.12x | 1.11 ms | 0.46 ms | 2.39x |
| `np.bincount(i16, bins=10, weights=f64)` | 2.42 ms | 0.65 ms | 3.75x | 0.93 ms | 0.34 ms | 2.74x |
| `np.bincount(i16, bins=200, weights=f64)` | 1.62 ms | 0.44 ms | 3.69x | 0.92 ms | 0.28 ms | 3.26x |
| `np.bincount(i16, bins=10000, weights=f64)` | 1.61 ms | 0.46 ms | 3.49x | 1.06 ms | 0.42 ms | 2.55x |
| `np.bincount(u8, bins=10, weights=f64)` | 2.41 ms | 0.63 ms | 3.84x | 0.94 ms | 0.34 ms | 2.75x |
| `np.bincount(u8, bins=200, weights=f64)` | 1.61 ms | 0.42 ms | 3.83x | 0.96 ms | 0.27 ms | 3.51x |

### Standalone kernel judge reports (`uv run judge run <k> --unlocked`)

| Kernel | Cases | ARM64 overall vs NumPy | ARM64 `n=1,048,576` | x86-64 overall vs NumPy | x86-64 `n=1,048,576` |
|---|---:|---:|---:|---:|---:|
| `argsort_f32` | 32,541 | 16.4x | 26.0x–27.2x | 9.63x | 11.4x–13.1x |
| `argsort_i32` | 10,115 | 24.8x | 27.3x full / 60.6x small | 13.0x | 9.55x full / 20.2x small |
| `argsort_u32` | 10,115 | 26.4x | 27.7x full / 67.1x small | 13.3x | 9.66x full / 20.7x small |
| `unique_i32` | 28,661 | 23.3x | 19.8x–20.4x | 32.0x | 23.6x–35.2x |
| `unique_counts_i32` | 32,033 | 4.96x | 0.37x binary / 5.30x 10-class | 6.57x | 0.76x binary / 3.07x 10-class |
| `unique_inverse_i32` | 61,968 | 96.1x | 45.8x–67.7x | 50.0x | 10.9x–17.0x |

## What changed in the building

- **Scalar type for `unique_*_i32`.** `judge/spec.py` defines scalar types `usize`, `i64`, `f32`, and `f64` (no `i32`). `unique_i32`, `unique_counts_i32`, and `unique_inverse_i32` take `int64_t lo` instead of `int32_t lo` and test `(uint64_t)(int64_t)x[i] - (uint64_t)lo < span`.
- **Wide-range `np.unique(x, return_counts=True)` on x86-64.** On x86-64, NumPy 2.5 serves wide `return_counts=True` alone via `x86-simd-sort` (4.85 ms for 1M uniform `int32`, 11.37 ms for 1M uniform `int64`), beating the radix sort (7.27 ms / 16.03 ms, 0.67x / 0.71x). `unique_radix` therefore declines `parts.counts && !need_order` on x86-64 (`#if !defined(__aarch64__)`), leaving it to NumPy (~0.99x–1.06x). On ARM64, where NumPy has no SIMD sort, wide `return_counts=True` gains 2.82x–3.13x and stays enabled. Plain `np.unique(x)` (NumPy hash table: 11x–23x) and `return_index`/`return_inverse` (timsort: 1.5x–17x) stay enabled on both architectures.
- **32-bit default `argsort` birthday-paradox ties.** At `n = 1,000,000`, random 32-bit uniform `int32`/`uint32` arrays contain ~116 ties and normal `float32` arrays contain ~10,000 ties. Under default `argsort` on ARM64, the sample catches dense ties and late ties decline after sorting (~0.93x–0.95x, within the 10–21% late-tie budget of [argsort-default-design.md](argsort-default-design.md)), while unique 32-bit arrays and smaller sizes gain cleanly.
- **NumPy 2.3 scalar `q` casting on `float32` `quantile`/`percentile`.** In NumPy 2.3, `np.quantile(x_f32, q)` casts Python `float` and `np.float64` scalars to `float32`, and `np.percentile(x_f32, q)` divides weak scalar `q` by `np.float32(100)`. `prepare_quantile` and `prepare_percentile` detect this at install time and route those scalars through the `q_is_f32` path on NumPy 2.3, while preserving NumPy 2.4+/2.5 weak-scalar and `float64` promotion rules.

## Documentation and verification

- New C kernels passed `uv run judge check <kernel> --unlocked` and `uv run judge run <kernel> --unlocked` on both ARM64 (Apple M1 Pro) and x86-64 (Intel Core i5-14600KF, pinned `taskset -c 0`).
- All 8 affected operations passed `uv run delivery check --only <op>` on both architectures (141,748 cases, 0 failures), along with `uv run delivery copies` (0 drifts), `tests/test_copies.py` (18/18), and `uv run docsite build` (16 pages).
