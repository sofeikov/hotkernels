# General axis reductions (`sum`, `mean`, `var`, `std`)

This design covers general axis reductions on plain, aligned, native-endian, C-contiguous `float64` and `float32` arrays for `np.sum`, `x.sum`, `np.mean`, `x.mean`, `np.var`, `x.var`, `np.std`, and `x.std`. It extends the existing 1D `sum_f64`/`sum_f32`/`mean_f64` hooks and the short last-axis `sum_rows_f64`/`sum_rows_f32` loops ([short-row-sum-design.md](short-row-sum-design.md)) to:

- arbitrary single axes (`axis=0`, middle axes, and `axis=-1` for widths 8 and larger),
- contiguous tuples of axes (such as `axis=(0, 1)` or `axis=(1, 2)`),
- `keepdims=False` and `keepdims=True`,
- `ddof` as a Python `int` with `0 <= ddof < mid` for `var` and `std`.

Every result matches NumPy bit for bit on finite outputs that raise no reported floating-point flag. Calls that produce a non-finite value, raise a reported flag, or fall outside the supported arguments go to NumPy.

## Decomposition of a reduction

For a C-contiguous array of shape `(d_0, d_1, ..., d_{k-1})`, any single axis `a` or contiguous range of axes `(a, a+1, ..., b)` collapses into three lengths:

- `outer = prod(d_0, ..., d_{a-1})` (number of independent slabs),
- `mid = prod(d_a, ..., d_b)` (number of elements reduced into each output element),
- `inner = prod(d_{b+1}, ..., d_{k-1})` (stride of the reduced axis in elements).

For example, reducing a `(4, 16, 3, 5)` array along `axis=1` gives `outer=4`, `mid=16`, `inner=15`. Reducing along `axis=(2, 3)` gives `outer=64`, `mid=15`, `inner=1`. Whole-array reduction (`axis=None`) gives `outer=1`, `mid=size`, `inner=1`.

The output shape omits dimensions `[a..b]` when `keepdims=False`, or replaces each of them with `1` when `keepdims=True`. For `axis=None` with `keepdims=False`, the output is a NumPy scalar; with `keepdims=True`, it is an array of shape `(1, ..., 1)` with `ndim` dimensions.

Non-contiguous axis tuples (such as `axis=(0, 2)` on a 3D array) and empty tuples `()` are declined to NumPy.

## Exact summation order in NumPy

NumPy 2.3–2.5 chooses one of two summation orders depending solely on `inner` (for aligned, native-endian, C-contiguous `float64` and `float32` buffers):

1. **`inner == 1` (last axis, axis followed only by length-1 dims, or `axis=None`):**
   Each of the `outer` slices of length `mid` is summed as `+0.0 + pairwise(slice, mid)`:
   - For `1 <= mid <= 7`, elements are added left to right starting from `-0.0` (then added to `+0.0`, so negative zeros sum to `+0.0`).
   - For `mid >= 8`, NumPy uses 8-lane pairwise summation (`BLOCK = 128`, `LANES = 8`), splitting blocks larger than 128 at `half = (n / 2) - ((n / 2) % 8)`. This is the exact order implemented by the existing `sum_f64` and `sum_f32` assembly kernels.

   For example, summing shape `(10, 1)` along `axis=0` has `inner=1` and `mid=10`, so NumPy uses 8-lane pairwise summation down the column rather than a sequential loop.

2. **`inner > 1` (`axis=0` with multiple columns, or any middle axis with `inner > 1`):**
   NumPy's `NpyIter` makes the contiguous inner columns the inner loop and walks `r = 0..mid-1` from `+0.0`:

   ```text
   out[o, c] = (((+0.0 + x[o, 0, c]) + x[o, 1, c]) + ... + x[o, mid-1, c])
   ```

   For example, summing shape `(200, 64)` along `axis=0` has `inner=64 > 1`, so each output column `c` is accumulated sequentially from row 0 to row 199.

Because the inner dimension `c` is contiguous in memory, a column-tiled C loop (`c` in tiles of `REDUCE_COL_TILE`) keeps the running accumulators in L1/registers and lets the compiler emit SIMD adds across contiguous columns.

## Exact `mean`, `var`, and `std` semantics

- **`mean`:** Compute `sum` in NumPy's order, then divide by `mid`.
  For `float64`, the division is `total / (double)mid`.
  For `float32`, NumPy's `um.true_divide(ret, np.intp(mid), out=ret, casting='unsafe')` promotes `(float32, intp)` to `float64`, divides in `float64`, and casts back to `float32`. The binding therefore computes `(float)((double)total / (double)mid)`. Dividing in `float32` would disagree with NumPy when `mid > 2^24` (where `(float)mid` loses precision).
- **`var`:** Two-pass tiled without allocating a full-size temporary array:
  1. Pass 1 computes the slice/tile mean in the exact order above.
  2. Pass 2 computes `d = x - m; sq = d * d;` and accumulates `sq` in the exact same order (`pairwise` when `inner == 1`, sequential row-by-row when `inner > 1`).
  3. Divide by `mid - ddof` (in `double` for both types, then cast to `float` for `float32`).

  The variance C translation unit sets `#pragma STDC FP_CONTRACT OFF` (and `#pragma clang fp contract(off)` under clang) so the compiler never fuses `acc += d * d` into an FMA instruction, which would differ from NumPy's separate `square` and `add` ufuncs.
- **`std`:** Apply correctly rounded `sqrt` (`float64`) or `sqrtf` (`float32`) to each `var` output element.

## Empty slices, flags, and decline rules

- **Reported FP flags and non-finite outputs:** The binding clears the four flags NumPy reports (`hk_clear_reported_float_flags()`) before running the loop. If any output element is non-finite (`!isfinite`), if a nonzero sum/sum-of-squares divides to a subnormal (`total != 0 && fabs(val) < DBL_MIN` or `FLT_MIN`), or if `hk_float_flags_reported()` is nonzero after the loop, the binding clears the flags, drops its output, and passes the call to NumPy so warnings, `errstate` errors, and NaN payloads match NumPy.
- **Empty reduced axis (`mid == 0`):** `sum` fills the output with `+0.0`. `mean`, `var`, and `std` decline before checking `outer == 0 || inner == 0`, so NumPy emits `"Mean of empty slice"` or `"Degrees of freedom <= 0 for slice"`.
- **Empty output (`outer == 0 || inner == 0` with `mid > 0`):** Returns a newly allocated empty array of the output shape with no warning, matching NumPy.
- **`ddof`:** Absent defaults to `0`. When given, it must be an exact Python `int` (`PyLong_CheckExact`, rejecting `bool`) with `0 <= ddof < mid`. Negative `ddof`, `ddof >= mid`, floats, or other types decline.
- **`keepdims`:** Absent/`np._NoValue` defaults to `False`. When given, it must be a Python `bool` (`PyBool_Check`).
- **Other arguments:** `dtype`, `out`, `where`, `initial` (`sum`), `mean`, and `correction` (`var`/`std`) must be absent or unset (`None` for `dtype`/`out`, `np._NoValue` for the others). Non-plain subclasses, misaligned arrays, non-native byte order, and non-C-contiguous arrays decline.
- **Threading:** Loops release the GIL via `HK_BEGIN_NOGIL(total_elements)`.

## Where it lives

Per [coverage-gaps-design.md](coverage-gaps-design.md), tiled C loops in the binding (`hotkernels/src/hotkernels/_binding/reduce_axis.c`) saturate vector add/sub/mul/sqrt throughput over contiguous column tiles while eliminating NumPy's per-row ufunc dispatch and `var`/`std`'s full-array temporary allocation. For `inner == 1` and `mid >= 8`, `sum` and `mean` (and pass 1 of `var`/`std`) reuse the existing `sum_f64` and `sum_f32` assembly kernels directly.

The loops are wired into:

- `function.sum` and `method.sum` (keeping the fast 1-argument `hk_try_sum` path for flat 1D/bool/int64/uint8/float32/float64 calls and `sum_rows_f64`/`sum_rows_f32` counters),
- `function.mean` and `method.mean` (`mean_f64` and new `mean_f32`),
- new `function.var` and `method.var` (`var_f64` and `var_f32`),
- new `function.std` and `method.std` (`std_f64` and `std_f32`).

All counters are marked `builtin=True` (C, exact) in `hooks.py`.

## Native benchmarks

Measured on Apple M1 Pro (ARM64) and Intel Core i5-14600KF (x86-64, Linux), best of 7 runs per call.

### Real-program end-to-end timings

| Program | Size | M1 Pro NumPy | M1 Pro `hotkernels` | Speedup | i5-14600KF NumPy | i5-14600KF `hotkernels` | Speedup | Reduction calls taken |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `dlfs_convnet` | small | 87.9 ms | 76.5 ms | **1.15x** | 163.8 ms | 119.8 ms | **1.37x** | 120 `sum_f64`, 300 `sum_rows_f64` |
| `dlfs_convnet` | large | 617.7 ms | 534.4 ms | **1.16x** | 1155.4 ms | 816.5 ms | **1.41x** | 18 `sum_u8`, 96 `sum_f64`, 240 `sum_rows_f64` |
| `sklearn_mlp` | small | 6.3 ms | 3.8 ms | **1.66x** | 5.4 ms | 4.0 ms | **1.33x** | 150 `sum_f64`, 450 `sum_rows_f64`, 150 `mean_f64` |
| `sklearn_mlp` | large | 159.6 ms | 129.7 ms | **1.23x** | 164.6 ms | 153.6 ms | **1.07x** | 900 `sum_f64`, 2700 `sum_rows_f64`, 900 `mean_f64` |
| `salib_sobol` | small | 10.5 ms | 7.5 ms | **1.41x** | 10.6 ms | 7.4 ms | **1.42x** | 186 `mean_f64`, 180 `var_f64`, 60 `std_f64` |
| `salib_sobol` | large | 358.2 ms | 290.1 ms | **1.23x** | 1138.5 ms | 928.2 ms | **1.23x** | 186 `mean_f64`, 180 `var_f64`, 60 `std_f64` |
| `perlin_noise` | small | 14.4 ms | 5.4 ms | **2.66x** | 17.3 ms | 5.4 ms | **3.19x** | 96 `sum_rows_f64` |
| `perlin_noise` | large | 1150.4 ms | 433.4 ms | **2.65x** | 2474.3 ms | 1576.4 ms | **1.57x** | 120 `sum_rows_f64` |

### Selected microbenchmarks

| Op | Type | Shape | Axis | M1 Pro NumPy | M1 Pro `hk` | Speedup | i5-14600KF NumPy | i5-14600KF `hk` | Speedup |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `sum` | `float64` | `(1000, 16)` | `-1` | 10.0 us | 2.5 us | **4.05x** | 13.7 us | 2.0 us | **6.76x** |
| `mean` | `float64` | `(1000, 16)` | `-1` | 11.3 us | 2.5 us | **4.52x** | 18.3 us | 3.1 us | **5.91x** |
| `var` | `float64` | `(1000, 16)` | `-1` | 32.7 us | 8.0 us | **4.12x** | 37.5 us | 10.1 us | **3.73x** |
| `std` | `float64` | `(1000, 16)` | `-1` | 33.5 us | 8.9 us | **3.77x** | 38.3 us | 11.0 us | **3.49x** |
| `sum` | `float32` | `(10000, 64)` | `-1` | 179.2 us | 32.9 us | **5.45x** | 167.9 us | 31.0 us | **5.41x** |
| `mean` | `float32` | `(10000, 64)` | `-1` | 184.0 us | 34.6 us | **5.31x** | 176.5 us | 62.4 us | **2.83x** |
| `sum` | `float64` | `(1000, 32)` | `0` | 19.7 us | 4.2 us | **4.74x** | 18.6 us | 3.0 us | **6.23x** |
| `var` | `float32` | `(1000, 32)` | `0` | 36.6 us | 5.3 us | **6.87x** | 41.1 us | 3.5 us | **11.71x** |
| `std` | `float32` | `(1000, 32)` | `0` | 35.7 us | 5.5 us | **6.45x** | 41.4 us | 3.5 us | **11.76x** |
| `var` | `float64` | `(1000, 1024)` | `0` | 881.0 us | 326.7 us | **2.70x** | 1090.8 us | 180.0 us | **6.06x** |
| `std` | `float64` | `(1000, 1024)` | `0` | 881.7 us | 302.3 us | **2.92x** | 1092.5 us | 181.4 us | **6.02x** |
| `var` | `float32` | `(10000, 64)` | `0` | 464.0 us | 88.7 us | **5.23x** | 579.4 us | 73.2 us | **7.92x** |
| `sum` | `float64` | `(2048, 2048, 2)` | `-1` | 24046.2 us | 1943.7 us | **12.37x** | 37545.8 us | 5820.7 us | **6.45x** |
| `sum` | `float32` | `(2048, 2048, 2)` | `-1` | 23747.6 us | 805.4 us | **29.48x** | 37583.8 us | 2297.5 us | **16.36x** |

On ARM64, all 72 microbenchmark cases are faster than NumPy (1.20x–29.48x). On x86-64, 71 of 72 cases are faster than NumPy (1.02x–16.36x); `mean` on `(64, 10000)` `float32` along `axis=0` measures 66.9 us vs 55.2 us (0.82x) due to the separate division/check pass over the 40 KB output buffer.

## What changed in the building

- **Clear reported FP flags after `sum_f64`/`sum_f32`:** On x86-64, `sum_f32` can leave `FE_INVALID` set even when returning a finite result (seen on `f32 5x9 m=extremes`); `try_sum_f32` already calls `hk_clear_reported_float_flags()` after `sum_f32` succeeds, and `reduce_axis.c` now does the same.
- **Exact single-precision division for `denom <= 2^24`:** When `denom` is exact in `float32`, `float(x) / float(denom)` matches `float(double(x) / double(denom))` bit for bit for all normal quotients (no double rounding is possible), allowing clang to emit vectorized `vdivps` instead of scalar `vdivsd` conversions.
- **Row unrolling and tile width:** `REDUCE_COL_TILE_F64 = 2048` and `REDUCE_COL_TILE_F32 = 4096` with 4-row unrolling for `sum`/`mean` and 2-row unrolling for `var`/`std` (keeping exact sequential addition order) eliminated the extra memory passes and store-forwarding stalls seen at smaller tile widths.
- **Non-finite decline for short rows:** `reduce_axis.c` declines any non-finite row sum (`!isfinite`, both `NaN` and `±inf`) instead of only `NaN`, matching `sum_f64`/`sum_f32`.
- **`ndarray.var`/`ndarray.std` omit `correction`:** Verified on NumPy 2.5 that `ndarray.var`/`ndarray.std` reject the `correction` keyword (only `np.var`/`np.std` accept it), so `method.var`/`method.std` omit it from their argument table.
