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

To be populated after native ARM64 (Apple M1 Pro) and x86-64 (Intel Core i5-14600KF) measurements.
