# `np.searchsorted` over a few elements: a count, not a search

This answers part (2) of [issue 225](https://github.com/sofeikov/hotkernels/issues/225). Binning data by a handful of edges, `np.digitize(x, edges)`, `np.searchsorted(edges, x)`, `pd.cut` and `pd.qcut`, searches a sorted array of 2 to about 30 elements for each of many needles. The search kernels were barely faster than NumPy in that shape: on float64 they take an array of fewer than 16 elements one needle at a time, with a binary search whose few branches per needle the processor cannot predict. On ARM64 the binding now answers such a call by counting, for each needle, the elements below it: a compare and an add per element, for two or four needles at once, and no branch.

Part (1) of the issue, taking a pandas `Index` as the needles, is not done here. pandas passes an `Index`, not an `ndarray`, and serving it would change the rule that the binding never converts an argument ([delivery-design.md](delivery-design.md)). That is the maintainer's decision. So `pd.cut` and `pd.qcut` are not faster yet: their search is still left to NumPy.

## The count

NumPy orders floats with `less(x, y) = x < y || (y is NaN && x is not NaN)`: NaNs last, `-0.0` equal to `+0.0`. The left side's answer for a needle `v` is the number of elements `e` with `less(e, v)`, and the right side's the number with `!less(v, e)`. On a sorted array both are counts, whatever the search that finds them.

Let `m` be the number of elements before the first NaN, which in a sorted array is the number that are not NaN. Then:

| Side | Answer | `v` a number | `v` a NaN |
|---|---|---|---|
| left | `m - #{e among the first m : e >= v}` | the count of `e < v` | no `e >= v`, so `m` |
| right | `m - #{e among the first m : e > v}`, plus `n - m` when `v` is a NaN | the count of `e <= v`; a NaN element is never `<= v` | every element, `n` |

So only the first `m` elements are compared, with ordinary IEEE compares, which are false for a NaN operand and hold `-0.0` and `+0.0` equal, as NumPy does. A true NEON compare is all ones, -1, so the count is the start value `m` plus the compares. int64 has no NaN, and `m = n`.

The result is NumPy's by construction: it is an index, and the count is the definition of the index NumPy's binary search finds. `delivery check` compares the two on every case below.

The loop copies the first `m` elements into a local array, then takes eight needles at a time for float64 and int64 (four vectors of two) and sixteen for float32 (four vectors of four, counted in 32-bit lanes and widened as they are stored), and the needles left over one at a time. It reads only the array's `n` elements and writes one position per needle, so an array that is not sorted gives a meaningless answer, as NumPy's binary search and the kernels do, not the same one, and stays inside its buffers. Neither array needs to be aligned.

## Where it stops

The count's cost grows with the length of the array, the search's with its logarithm. Measured on the Apple M1 Pro, against the kernels with a million random needles, through `ctypes` for the count, left side, at a load average of 11.7 to 14.9:

| Elements | float64 kernel | count | float32 kernel | count | int64 kernel | count |
|---|---|---|---|---|---|---|
| 2 | 5.58 ms | 0.25 ms | 0.51 ms | 0.16 ms | 0.62 ms | 0.25 ms |
| 6 | 8.45 ms | 0.61 ms | 0.55 ms | 0.36 ms | 1.02 ms | 0.62 ms |
| 8 | 13.29 ms | 0.78 ms | 0.54 ms | 0.43 ms | 1.01 ms | 0.78 ms |
| 10 | 12.32 ms | 0.99 ms | 0.57 ms | 0.53 ms | 1.20 ms | 0.99 ms |
| 12 | 13.65 ms | 1.11 ms | 0.57 ms | 0.64 ms | 1.21 ms | 1.15 ms |
| 14 | 18.05 ms | 1.36 ms | 0.58 ms | 0.72 ms | 1.20 ms | 1.36 ms |
| 16 | 1.47 ms | 1.53 ms | 0.57 ms | 0.81 ms | 1.01 ms | 1.52 ms |
| 32 | 1.84 ms | 3.01 ms | 0.69 ms | 1.55 ms | 1.23 ms | 3.02 ms |
| 64 | 1.53 ms | 5.90 ms | 0.88 ms | 3.10 ms | 1.48 ms | 6.59 ms |

The right side and float32 needles against float64 give the same picture; sorted needles make the float64 kernel's branches predictable (1.07 ms to 4.03 ms below 16 elements) and leave the count's time as it is. From 16 elements the float64 kernel searches sixteen needles at once without a branch and is level with the count; the float32 and int64 kernels search in vectors at every length and are faster from 12 and 14 elements. So the binding counts up to:

- **15 elements of float64**, with float64 needles or with float32 needles converted to float64, as the kernels take them;
- **10 elements of float32**;
- **12 elements of int64**, where the count and the kernel are about level (1.05x).

The limits are `SEARCH_EDGES_MAX_F64`, `_F32` and `_I64` in `hook_method.c`. Every needle count is counted, one needle included: below eight needles the loop is a few compares per needle, less than the search's branches.

## What is served

The count sits inside `run_search` in the method hook of `searchsorted`, in front of the kernels, so it serves every call the search kernels take, with an array short enough: `np.searchsorted(a, v)` and `a.searchsorted(v)` on either side, a contiguous array of needles of any shape or one number, float32 needles against float64, and `np.digitize(x, bins)` with either `right=`, which calls `np.searchsorted`, increasing bins or decreasing ones (whose reversed view is the contiguous array). Each call is counted under `searchsorted_edges_f64`, `searchsorted_edges_f32` or `searchsorted_edges_i64`, loops built into the binding, which `report()` lists as `searchsorted <= 15`, `<= 10` and `<= 12`.

Not served, and left to NumPy as before:

- **`pd.cut` and `pd.qcut`**, which pass a pandas `Index` as the needles (part (1) above).
- **scikit-learn's `KBinsDiscretizer`**, which searches one column of a C-ordered matrix at a time, `np.searchsorted(edges[1:-1], X[:, j], side="right")`: the needles are strided.
- **`np.histogram` with given edges**, which searches the sorted data for the edges, the opposite shape.

## x86-64

Not built there. The x86-64 kernels search in step with gathers from four needles up, at every length, and NumPy's x86-64 search has a cost of its own that was not measured against a count in AVX2. ARM64 only, until it is measured; on x86-64 the kernels take these calls as before.

## Checked

- `uv run delivery check`: 19,342 new cases. Each of the four element types (float64, float64 with float32 needles, float32, int64), both sides, every array length from 0 to 17 and 20, 24, 32, 48 and 64, so either side of each limit, with 1, 7, 8, 9, 15, 16, 17 and 100 needles, either side of the eight and sixteen counted at once; arrays of random values, ties, infinities, a NaN tail, all NaN, mixed zeros of both signs and one value, against random needles, needles drawn from the array, NaNs, infinities and zeros of both signs, and for int64 the type's extremes. Then the spellings at seven elements, `np.digitize` with `right=` on increasing and decreasing bins, one number as the needle, a `sorter` and strided needles (NumPy's), and every layout of a short array and of its needles. The existing cases name the count where the array they search is short enough. All pass.
- `install()`'s self-test probes each count with a seven-element array whose last element is NaN for the floats, needles at and between every element, NaNs among them, with both sides and `np.digitize`.
- A mutation of the right side's compare is caught by the self-test; one of the compare of the needles left over, which the probe does not reach, by 1,455 cases.

## Speed

`np.searchsorted` from Python on the Apple M1 Pro, NumPy 2.5.5, best of seven calls, NumPy against the binding, 2,000,000 needles, left side, random and sorted needles. Before this change at a load average of 30 falling to 12, after it at 9.3 to 8.5; each ratio is against NumPy in the same run:

| Elements | Needles | Before: NumPy | binding | | After: NumPy | binding | |
|---|---|---|---|---|---|---|---|
| float64, 2 | random | 22.6 ms | 12.5 ms | 1.81x | 22.9 ms | 0.58 ms | 39x |
| float64, 6 | random | 27.2 ms | 21.9 ms | 1.25x | 26.6 ms | 1.29 ms | 21x |
| float64, 10 | random | 32.3 ms | 26.8 ms | 1.21x | 28.0 ms | 1.98 ms | 14x |
| float64, 2 | sorted | 2.91 ms | 3.99 ms | 0.73x | 2.96 ms | 0.54 ms | 5.5x |
| float64, 6 | sorted | 6.74 ms | 6.04 ms | 1.12x | 6.51 ms | 1.24 ms | 5.2x |
| float64, 10 | sorted | 8.40 ms | 7.86 ms | 1.07x | 7.79 ms | 1.97 ms | 4.0x |
| float64 with float32 needles, 6 | random | 31.5 ms | 24.6 ms | 1.28x | 19.6 ms | 1.70 ms | 12x |
| float32, 6 | random | 30.4 ms | 1.05 ms | 29x | 31.6 ms | 0.71 ms | 45x |
| int64, 6 | random | 5.61 ms | 2.04 ms | 2.74x | 5.47 ms | 1.29 ms | 4.2x |

The issue's shape, 6 edges and 2,000,000 needles, was 1.25x faster than NumPy here and is now about 21x with random needles; sorted needles gain less, since NumPy's branches are then predicted, but the binding was slower than NumPy on them at 2 elements and level with it up to 10, and is now 4x to 5.5x faster. At 16 elements and more nothing changed: the kernels take the call as before.

`uv run delivery time --only searchsorted` has three statements over six elements, timed here at a load average of 20 to 35 (not recorded under `delivery/results/`, the machine being too busy for a full run): `np.digitize(x, bins)` with 6 float64 bin edges 1.19x faster than NumPy at 16 values, 5.44x at 4,096 and 22.8x at 1,048,576 (14.8 ms to 651 µs); `np.searchsorted(a, v)` on float32 1.48x, 7.26x and 40.7x; `np.searchsorted(a, v, side='right')` on int64 1.39x, 3.17x and 4.30x.
