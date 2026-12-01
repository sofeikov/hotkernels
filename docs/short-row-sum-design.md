# `np.sum(x, axis=-1)` along a short last axis

This answers the package's half of [issue 319](https://github.com/sofeikov/hotkernels/issues/319). The lazy layer's half, a sum of a product along such rows made by one loop of the fused module, is built and described in [lazy-codebases-findings.md](lazy-codebases-findings.md#a-sum-along-a-short-last-axis). It was written with the code, in the same pull request.

Every figure here is ARM64's, measured on an Apple M1 Pro with NumPy 2.5.5, from Python, while other agents were working on the same machine; the load average is given with each table. The ratios are what to read.

## Summary

- **`np.sum(x, axis=-1)` and `x.sum(axis=-1)` on rows of one to seven float32 or float64 elements are served** by two loops of the binding's own, `sum_rows_f64` and `sum_rows_f32`, at the function and method hooks `sum` already has. A call-level hook, as for `m.any(axis=1)` and `np.argmax(m, axis=1)`.
- **The result is NumPy's bit for bit.** NumPy adds a row of fewer than eight elements from left to right, starting from +0.0; the loops make the same additions in the same order. That is shown from NumPy's source and by randomized comparison for every width, both types and four spellings ([The order NumPy adds in](#the-order-numpy-adds-in)).
- **NumPy calls its loop once for every row,** about 6 ns a row; the loops take 0.15 to 0.9 ns a row. A million rows of two float64 are about 17x faster than NumPy, rows of seven about 7x, rows of two float32 about 40x.
- **`perlin_noise`**, the program issue 319 was found in, spends 38% of its time in 20 such sums along rows of two. Eagerly with `install()` it goes from level with NumPy to 1.62x to 1.65x faster ([below](#perlin_noise)).
- **Not served:** rows of eight or more, which NumPy adds in another order; `np.add.reduce(x, axis=-1)` and `np.mean(x, axis=-1)`, which have no hook; `keepdims`, `initial`, `where`, a `dtype` or an `out` other than None; and every layout but a plain, aligned, C-ordered array.

## The order NumPy adds in

### From the source

NumPy 2.5.5, `numpy/_core/src/umath/`.

1. **The result starts at the identity.** `PyUFunc_ReduceWrapper` (`reduction.c`) asks the loop for an initial value with `get_reduction_initial`. For `np.add` on a number type that is `get_initial_from_ufunc` (`legacy_array_method.c`), which gives the ufunc's identity, 0, as the element type's +0.0, whether or not the reduction is empty; only object arrays copy their first element instead. Every element of the result is set to +0.0 and no element of the input is skipped.
2. **Each row is added to it by the float add loop.** For a reduction the loop is called with the output's step 0 and the output equal to the first input, and does (`loops_arithm_fp.dispatch.c.src`)

   ```c
   *((@type@*)src0) @OP@= @TYPE@_pairwise_sum(src1, len, ssrc1);
   ```

   so a row of `n` elements in one call becomes `+0.0 + pairwise_sum(row)`.
3. **A run of fewer than eight is added from the left.** `pairwise_sum` (`loops_utils.h.src`) begins

   ```c
   if (n < 8) {
       @type@ res = -0.0;
       for (i = 0; i < n; i++) {
           res += @trf@(*((@dtype@*)(a + i * stride)));
       }
       return res;
   }
   ```

   and from eight elements on keeps eight running sums and adds them as a tree. For float32 `@type@` is `npy_float`: the additions are in float32, as for float64 they are in float64.

So a row of 1 to 7 elements is `+0.0 + (((-0.0 + x0) + x1) + ... + x[n-1])`. `-0.0 + x0` is `x0`, but for a signalling NaN, which it quiets and raises the invalid flag for; the outer `+0.0` turns a sum of `-0.0` into `+0.0`, so a row of negative zeros sums to `+0.0`.

**Whichever way NumPy walks the rows, the bits are these.** Should the iterator make the rows the inner loop, the add loop is called elementwise, `out[r] = out[r] + x[r, j]` one column at a time from +0.0: the same additions in the same order, differing from the form above only in the sign of a zero along the way, and both end at `+0.0` where the row's sum is a zero. **What would change them is a row cut in two:** two calls of the loop on one row add `+0.0 + pairwise(first part) + pairwise(second part)`, another order. That happens when NumPy buffers the input, which it does for an array whose elements are not aligned to their size (in blocks of 8,192 elements, not a multiple of every row width) or not in native byte order. Both are declined.

### From randomized comparison

A script, not kept in the repository since `delivery check` now holds the comparison, builds arrays and compares the bits NumPy gives with three models, each made of NumPy's own elementwise additions:

- **left to right:** `+0.0 + (((-0.0 + x0) + x1) + ...)`,
- **first element first:** `x0 + ((-0.0 + x1) + x2 + ...)`, which a reduction that copied the first element instead of starting from the identity would give,
- **eight running sums,** for rows of eight: `+0.0 + (((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7)))`.

On widths 1 to 9, float64 and float32, the shapes (1, w), (3, w), (5, w), (1000, w), (5000, w), (40000, w), (7, 9, w), (3, 4, 50, w) and (2048, 64, w), and values of mixed magnitudes (random normals scaled by 2^-30 to 2^30), rows that cancel (a large element, ones, and its negation), zeros of both signs and ±1, rows of negative zeros only, specials (±0, ±inf, NaN, ±1e308, the smallest subnormal) and plain normals, through `np.sum(x, axis=-1)`, `np.sum(x, x.ndim - 1)`, `x.sum(axis=-1)` and `np.add.reduce(x, axis=-1)`:

| Width | Left to right | First element first | Eight running sums |
|---|---|---|---|
| 1 to 7 | Every array, both types, all four spellings | Differs on 21 to 43 of 54 arrays per width | |
| 8 | Differs on 25 to 33 of 54 | Differs | Every array |
| 9 | Differs | Differs | |

The four spellings agree with each other everywhere: `np.sum` and `x.sum` along the last axis are `np.add.reduce` along it. So widths 1 to 7 are taken and 8 and more are NumPy's. Width 8 is the eight-sum tree exactly and could be served by a loop of its own; nothing found so far sums rows of eight, and it is left.

`delivery check` carries the proof forward: its cases for this loop sweep widths 1 to 9 over every value class of the judge, rows of mixed magnitudes, cancelling rows, rows of negative zeros, rows holding two quiet NaNs of different bits (the sum is the first NaN the additions meet, so an addition made in another order or with its operands swapped gives other bits), signalling NaNs, and the flags left after the call.

## Where it lives

**A loop of the binding's own, not a kernel.** The precedents are the loops for `np.argmax(m, axis=1)` on narrow rows and for accumulations down the columns of a matrix: where the order of NumPy's operations is fixed and simple and the gain is in how the rows are walked, plain C in the hook file gives NumPy's bits by construction, and the judge has nothing to time that `delivery check` does not already compare. A kernel would need a spec, a naive C reference and a judge case for each width for a loop of one addition per element.

**The function and method hooks of `sum`.** `np.sum(x, axis=-1)` on a plain ndarray goes from NumPy's Python wrapper straight to `np.add.reduce`; it never calls `x.sum`. `x.sum(axis=-1)` is the method, which calls `_methods._sum`, which calls `np.add.reduce` too. So both hooks take it, as both already take `np.sum(x)` and `x.sum()`. `np.add.reduce` itself has no hook: hooking the ufunc type's `reduce` would put a test on every reduction of every ufunc in the process, and NumPy's own Python functions call it inside many calls. `np.mean(x, axis=-1)` reaches it that way and stays with NumPy.

**The loop.** One function per element type, with a branch per width from 1 to 7 so that the width is a constant in each: the compiler unrolls the row's additions and runs several rows at once in vector lanes, which keeps each row's additions in their order. It reads each element once and touches no Python object, so it releases the interpreter lock from 8,192 elements, as the other loops do.

**What the hooks take.** A plain ndarray (not a subclass, so `np.matrix`, `np.memmap` and masked arrays go to their own methods and then to NumPy) of float32 or float64, in native byte order, aligned, C-ordered, of two or more dimensions, whose last axis has 1 to 7 elements; an array with no rows is taken and gives an empty result. `axis` is the Python int -1 or `ndim - 1`, by position or keyword: `np.int64(-1)`, `True`, a tuple and any other axis are NumPy's. `dtype` and `out` absent or None. `keepdims`, `initial` and `where` given at all, even at their defaults, are NumPy's, as for the other rows paths. A one-dimensional array is not taken this way: its sum along its only axis is a number, which `np.sum(x)` already serves.

**Flags.** NumPy clears the four flags it reports before its loop and warns, or raises under `np.errstate`, for any its additions set: an overflow, infinities of both signs, a signalling NaN. The binding clears the same four before the loop and reads them after; a call whose additions set one is thrown away and passed on, so that the warning, and the NaN that comes back, are NumPy's. A quiet NaN raises nothing, but a call in which any row sums to NaN is passed on as well: which NaN an addition of two NaNs gives depends on the order of its operands, and the C does not fix that order. The compiler may swap the operands of an addition, and x86-64 keeps the first operand's NaN, so on CI's Linux runner rows holding two NaNs of different bits came out with the other NaN. The loop notes a NaN sum as it goes and the call is NumPy's; data without NaN pays nothing for it. The inexact flag is left as the additions leave it, which is what NumPy leaves.

**Counting.** A call taken counts under `sum_rows_f64` or `sum_rows_f32`, rows of `report()` marked C, which the first line does not count among the kernels. A call not taken counts once under `sum`, at whichever hook it reached.

## Measurements

`np.sum(x, axis=-1)` from Python, random normal values, plain NumPy against `install()`, each the quickest of 7 runs, the two ways timed in turn. Load average 5.7 to 12.3 (other agents' work).

| Shape | Type | NumPy | hotkernels | Speedup | ns a row |
|---|---|---|---|---|---|
| 1,000 × 2 | float64 | 6.9 µs | 0.4 µs | 16.5x | 0.42 |
| 1,000 × 7 | float64 | 8.2 µs | 1.0 µs | 8.5x | 0.97 |
| 100,000 × 2 | float64 | 566 µs | 25.8 µs | 22.0x | 0.26 |
| 100,000 × 3 | float64 | 594 µs | 34.2 µs | 17.4x | 0.34 |
| 100,000 × 4 | float64 | 619 µs | 49.2 µs | 12.6x | 0.49 |
| 100,000 × 5 | float64 | 637 µs | 64.4 µs | 9.9x | 0.64 |
| 100,000 × 6 | float64 | 654 µs | 79.5 µs | 8.2x | 0.80 |
| 100,000 × 7 | float64 | 674 µs | 89.2 µs | 7.6x | 0.89 |
| 1,000,000 × 2 | float64 | 5.78 ms | 0.35 ms | 16.7x | 0.35 |
| 1,000,000 × 4 | float64 | 6.12 ms | 0.63 ms | 9.7x | 0.63 |
| 2,048 × 2,048 × 2 | float64 | 23.9 ms | 1.37 ms | 17.4x | 0.33 |
| 1,000 × 2 | float32 | 7.1 µs | 0.3 µs | 25.3x | 0.28 |
| 100,000 × 2 | float32 | 589 µs | 14.1 µs | 41.8x | 0.14 |
| 100,000 × 4 | float32 | 632 µs | 25.9 µs | 24.4x | 0.26 |
| 100,000 × 7 | float32 | 653 µs | 82.6 µs | 7.9x | 0.83 |
| 1,000,000 × 2 | float32 | 5.67 ms | 0.14 ms | 41.9x | 0.14 |
| 2,048 × 2,048 × 2 | float32 | 23.8 ms | 0.65 ms | 36.6x | 0.16 |

NumPy spends about 6 ns a row whatever the width: one call of its loop per row. Rows of two to four run in vector lanes; rows of five to seven are not vectorized by clang and cost about 0.13 ns an element, still 7x to 10x ahead. The fused module's NEON loop ([lazy-codebases-findings.md](lazy-codebases-findings.md#a-sum-along-a-short-last-axis)) is the way to close that should a program need it.

### `perlin_noise`

`prototypes/lazy/programs/codebases.py`'s `perlin_noise` at the large size, an image of 2,048 × 2,048 and five octaves, run eagerly: plain NumPy, then `install()`, then `install()` with `np.sum`'s function hook taken out again, which is what `install()` did for this program before; in turn, five rounds, the quickest of each. Its result is the same bits all three ways. Two takes, load average 9.4 to 12.4, with spikes in single runs.

| | NumPy | `install()` | vs NumPy | `install()` without the sum along rows | vs NumPy |
|---|---|---|---|---|---|
| First take | 1,276 ms | 775 ms | 1.65x | | |
| Second take | 1,263 ms | 778 ms | 1.62x | 1,298 ms | 0.97x |

One installed run takes 20 calls with `sum_rows_f64`, the four dot products of each of five octaves, and leaves none of them; the rest of what it takes (`x += y` and `x *= y` in place, 55 calls, and 15 small ufunc calls) was taken before and gains nothing measurable here, as the column without the sum shows. The program was level with NumPy under `install()` before ([lazy-codebases-findings.md](lazy-codebases-findings.md#on-arm64), 1.01x); it is 1.62x to 1.65x now, eagerly, with no change to its code. At the small size, 256 × 256 and four octaves, it is 1.65x (15.6 ms against 9.5 ms) and 1.08x without the sum.

## Left open

- **Rows of eight.** NumPy's order there is the eight-sum tree, shown above; a loop of its own would serve it.
- **`np.add.reduce(x, axis=-1)` and `np.mean(x, axis=-1)`,** which need a hook on the ufunc type's `reduce`.
- **`np.max` and `np.min` along short rows,** which the lazy layer found depend on the row's length and the number of rows for the sign of a zero and which NaN wins, on x86-64.
- **x86-64.** The loop is plain C and is compiled for both architectures; the figures above are ARM64's only.
