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

## Documentation and verification

- New C kernels are verified with `uv run judge check <kernel> --unlocked` and `uv run judge run <kernel> --unlocked` on both ARM64 and x86-64.
- All hooks and builtins are verified with `uv run delivery check`, `uv run delivery copies`, and `uv run docsite build` on both architectures.
- Native ARM64 (Apple M1 Pro) and x86-64 (Intel Core i5-14600KF, pinned `taskset -c 0`) timings are recorded in this document, `docs/benchmarks.md`, and the kernel `attempts.md` logs.
