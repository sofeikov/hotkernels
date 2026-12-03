# `np.nanmean`, `np.nanvar` and `np.nanstd` on float64, in NumPy's order

This answers [issue 214](https://github.com/sofeikov/hotkernels/issues/214), a follow-up of the bottleneck work ([bottleneck-design.md](bottleneck-design.md)), which measured NumPy's own NaN-aware mean and standard deviation at about six times `np.sum`. It was written with the code, in the same pull request.

Every figure here is ARM64's, measured on an Apple M1 Pro with NumPy 2.5.5 while other agents were working on the same machine, at the load averages given with each table. The ratios are what to read.

## Summary

- **`np.nanmean`, `np.nanvar` and `np.nanstd` are Python code** that copies the array with +0.0 over every NaN, counts the numbers, sums the copy with `np.sum`, divides, and for the variance subtracts the mean, squares and sums again. Two kernels make the same operations without the copy: `nanmean_f64`, and `nanvar_f64`, whose square root the binding takes for `np.nanstd`.
- **The result is NumPy's bit for bit,** NaN, infinities and signed zeros included, on every input: no NaN of the input reaches an operation, so every NaN the arithmetic makes is the processor's default one, made as NumPy's arithmetic makes it. The order is shown from NumPy's source, by an emulation in Python, by the judge with NumPy as the oracle, and by a differential test ([The order](#the-order)).
- **Served:** a float64 `ndarray` in native byte order, C- or F-contiguous, of any shape, aligned or not, with at least one element; `axis` left out or `None`, or 0 or -1 for one dimension; `ddof` a Python int; no `dtype`, `out`, `keepdims=True`, `where`, `mean` or `correction`. **Left to NumPy,** which answers and warns as before: every element NaN, no degree of freedom, a result that is not finite, and any floating-point flag NumPy reports raised by the kernel (an underflow; a signalling NaN, which the kernel's comparison flags and NumPy's `isnan` does not).
- **Assembly on both architectures.** The judge finds the ARM64 kernels 1.79x (`nanmean_f64`) and 2.26x (`nanvar_f64`, after its second attempt) faster than the naive C across its sizes, and the x86-64 kernels 2.15x and 2.54x on the Intel Core i5-14600KF.
- **From Python** `np.nanmean` is about 4x faster than NumPy at a million elements, 12x at 4,096 and 120x at 16; `np.nanstd` and `np.nanvar` about 5.5x, 14x and 200x, against NumPy's figures on a quiet machine. Measured on a busy one, where NumPy's copies suffer more, the ratios at a million elements read 12x to 18x ([Measurements](#measurements)).
- **Left for later:** the axis forms (`axis=-1` of a C-ordered matrix falls out of the same order a row at a time; `axis=0` does not), `dtype=`, `keepdims=True` and float32.

## The order

### From the source

`numpy/lib/_nanfunctions_impl.py`, the same in NumPy 2.3, 2.4 and 2.5, for a float64 array `a` and the arguments served:

1. `_replace_nan(a, 0)`: `mask = np.isnan(a)`, then `arr = np.array(a, subok=True, copy=True)` and `np.copyto(arr, 0, where=mask)`. The copy keeps the input's layout (order `K`): a C-contiguous input gives a C-contiguous copy, an F-contiguous one an F-contiguous copy, and either is a new, aligned buffer. The zero written is `+0.0`.
2. `cnt = np.sum(~mask, axis=axis, dtype=np.intp, ...)`: the count of the numbers, exact.
3. `tot = np.sum(arr, axis=axis, ...)`: `np.add.reduce` over every axis of the copy. NumPy's reduction iterator coalesces a contiguous buffer reduced over all its axes into one run in the order of memory, and adds it with `pairwise_sum` (`numpy/_core/src/umath/loops_utils.h.src`), as for a one-dimensional array: fewer than 8 elements one after another; up to 128 in eight running sums combined as `((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))`, the last `n mod 8` added after; longer runs split at `n / 2` rounded down to a multiple of 8. The reduction starts from +0.0: `tot = 0 + pairwise(arr)`. That is the order `kernels/sum_f64/spec.py` sets out. An unaligned input, which `np.sum` itself would add in blocks of 8,192, is copied into an aligned buffer first, so the order is the same for it.
4. `np.nanmean`: `_divide_by_count(tot, cnt)` is `tot.dtype.type(tot / cnt)`, a float64 division by the count converted to a double, under `np.errstate(invalid="ignore", divide="ignore")`. With no number, NumPy warns "Mean of empty slice".
5. `np.nanvar` forms the mean the same way, with `keepdims=True`, which changes no addition. Then `np.subtract(arr, avg, out=arr)`, `_copyto(arr, 0, mask)` and `np.multiply(arr, arr, out=arr)`: at a number `d = x - mean` and `d * d`, two roundings; at a NaN's place `+0.0`. `var = np.sum(arr, ...)`, the same pairwise sum from +0.0. `dof = cnt - ddof` in int64; `var / dof` the same way as the mean, and where `dof <= 0` NumPy writes `np.nan` and warns "Degrees of freedom <= 0 for slice".
6. `np.nanstd` returns `var.dtype.type(np.sqrt(var))`, a correctly rounded square root. It calls `np.nanvar` through the module's own name, which is the same function object as `np.nanvar`.

So the result depends only on the order of the elements in memory, and a kernel that reads the input's buffer as NumPy's copy holds it, a NaN as +0.0, and makes those operations in that order gives the same bits. The zeros are part of the order: they are added in the NaNs' places, and a NaN beside `-0.0` makes a sum of zeros `+0.0`.

### Checked

- **An emulation in Python** of the steps above, the pairwise sum written out, against `np.nanmean`, `np.nanvar` and `np.nanstd` with `ddof` 0, 1 and 2: 600 random arrays of 1 to 4,096 elements, NaN shares of 0 to 90%, negative zeros in a fifth of them, one-dimensional and as C- and F-ordered matrices and C-ordered arrays of three dimensions. Every result equal in its bits; the only differences were the calls without a degree of freedom, where NumPy writes NaN, as above.
- **The judge,** with NumPy as the oracle (`kernels/nanmean_f64/spec.py`, `kernels/nanvar_f64/spec.py`): every size to 65 and powers of two and their neighbours to 4,194,305, the judge's value classes, and five classes of the specs' own (nine NaNs in ten; NaNs of several signs, payloads and quietness; zeros of both signs and NaN; values offset by 10^6 with a NaN in five; runs of 37 NaNs); `ddof` 0, 1, 2, -1 and 10^8 for the variance. 22,228 and 36,108 cases, all passing, for both the naive C and the ARM64 assembly.
- **A differential test** of the installed package against NumPy, `np.nanmean`, `np.nanvar` and `np.nanstd(ddof=1)` on every n from 1 to 3,000 and 300 random n up to 3,000,000, at random element offsets, NaN shares of 0 to 95% and negative zeros: bits and types equal everywhere.
- **`delivery check`**: 16,904 cases of the three calls with and without hotkernels, of 598,850 in all after merging `main` and the quantile work, every one passing.

## What is served

The function hooks on `np.nanmean`, `np.nanvar` and `np.nanstd` (`hook_function.c`), as `np.median` is hooked. The array must be exactly an `ndarray` of float64 in native byte order with at least one element, C- or F-contiguous, of any number of dimensions, a zero-dimensional array included; aligned or not. `axis` left out or `None`, or for one dimension the Python int 0 or -1, which reduce the same axis. `dtype` and `out` left out or `None`, `keepdims` left out or `False`. `where`, and for the variance `mean` and `correction`, left out, or `np._NoValue`, which is what NumPy's `nanstd` passes `nanvar` for each keyword it leaves at its default. `ddof` left out or a Python int of at most 2^32 in magnitude, so that `count - ddof` is exact.

The binding clears the four flags NumPy reports, calls the kernel with the interpreter lock released from 8,192 elements, and keeps the result only if it is finite and no flag was raised. Otherwise NumPy answers the call as before, with its warnings and under `np.errstate` its errors: every element NaN (the kernel's `0 / 0` raises invalid), no degree of freedom (the kernel returns NaN), an infinity in the input or an overflow (a result that is not finite), a mean or a square that underflows (NumPy raises under `np.errstate(under="raise")`), and a signalling NaN (the kernel's quiet comparison raises invalid for one; NumPy's `isnan` does not, and its answer is the same, only not faster). For `np.nanstd` the binding takes the square root of `nanvar_f64`'s result.

A call of `np.nanmean` or `np.nanvar` not taken is counted as `nanmean` or `nanvar`. A call of `np.nanstd` not taken is not counted at its own hook: NumPy's `nanstd` calls `np.nanvar` with the same arguments, whose hook counts it. In `report()` the two kernels are the rows `np.nanmean` and `np.nanvar, nanstd`.

## The kernels

`nanmean_f64(x, n)` returns the mean, `nanvar_f64(x, n, ddof)` the variance; both take `n >= 1`. Their naive C is NumPy's recursion with `x == x ? x : 0.0` in place of each element, and for the second sum `(x - mean) * (x - mean)` with `#pragma STDC FP_CONTRACT OFF`.

On ARM64 both walk NumPy's tree with an explicit stack below `sp`, one leaf at a time, as `sum_f64`'s first version did. A NaN is masked away: `fcmeq` of a vector with itself and `and` with the mask make it `+0.0`; the masks, -1 as integers, are subtracted from counters. Sixteen vector instructions per eight elements, four cycles on the M1 Pro's four vector pipes, more than the three cycles of an addition's latency, so leaves side by side, which made `sum_f64` faster, would gain little. In the second walk of `nanvar_f64` a finite mean makes the mask unnecessary: `x - mean` is NaN exactly where `x` is, and so is its square, and `fmaxnm` with `+0.0` turns that NaN into `+0.0` and leaves every other square, `+0.0` or more, as it is (1.095x by `judge compare`). A mean that is not finite keeps the masked walk.

| | `nanmean_f64` | `nanvar_f64` |
|---|---|---|
| vs naive C, the judge's eleven sizes | 1.79x [1.79 – 1.80] | 2.26x [2.25 – 2.27] |
| at 4,096 | 729.7 ns, 1.70x | 1.5 µs, 2.29x |
| at 1,048,576 | 193.8 µs, 1.82x | 390.0 µs, 2.34x |
| vs NumPy, from the judge | 26.4x | 30.1x |
| load average | 86 | 88 |

The logs are `kernels/nanmean_f64/arm64/attempts.md` and `kernels/nanvar_f64/arm64/attempts.md`.

### x86-64

On x86-64 both walk the tree the same way, with `sum_f64`'s x86-64 stack and without its pairs, quads and rotations: on the Intel Core i5-14600KF leaves in pairs were not faster for `nanmean_f64` (0.993x), since four vector instructions a vector of four (`vcmpunordpd`, `vandnpd`, `vpsubq` into NaN counters, `vaddpd`) take longer than an addition's latency. A leaf adds two blocks of eight a step, and from 1,048,576 elements runs a copy of its loop that prefetches 2 KB ahead (1.15x to 1.20x from 4,194,304 elements).

`fmaxnm`'s trick does not carry over: `vmaxpd` turns a NaN into `+0.0` in one instruction too, but it raises the invalid-operation flag for a quiet NaN, and the binding hands such a call back to NumPy. The judge does not see flags; `delivery check` failed every `np.nanvar` case with it. So the second walk of `nanvar_f64` with a finite mean masks with `vcmpunordpd` of the square instead, which raises nothing for a quiet NaN, and folds the load into `vsubpd` by subtracting `x` from the mean (the square is the same). An array the first walk found no NaN in skips the mask: `vsubpd`, `vmulpd`, `vaddpd`, 1.15x over the masked walk by `judge compare`.

| | `nanmean_f64` | `nanvar_f64` |
|---|---|---|
| vs naive C, the judge's eleven sizes | 2.15x [2.14 – 2.16] | 2.54x [2.53 – 2.55] |
| at 4,096 | 461.3 ns, 2.27x | 546.7 ns, 3.30x |
| at 1,048,576 | 166.2 µs, 2.16x | 277.1 µs, 1.99x |
| vs NumPy, from the judge | 48.6x | 45.7x |
| load average | 10.4 | 8.8 |

The judge's arrays have no NaNs, so `nanvar_f64`'s figures are those of its unmasked second walk. The logs are `kernels/nanmean_f64/x86_64/attempts.md` and `kernels/nanvar_f64/x86_64/attempts.md`.

## Measurements

`uv run delivery time --only nanmean` and `--only nanvar`, normally distributed float64 with a tenth of the elements NaN at random places, the best of nine alternating batches each side. Two runs each, at load averages of 93 to 111 (the machine was in use by other agents); the two agree within 4% for hotkernels and within a third for NumPy, whose call, with its copies, suffers more from the load. The second run:

| Statement | Elements | NumPy | hotkernels | Faster by |
|---|---|---|---|---|
| `np.nanmean(x)` | 16 | 5.96 µs | 43.4 ns | 137x |
| | 4,096 | 11.4 µs | 763 ns | 14.9x |
| | 1,048,576 | 2.31 ms | 190 µs | 12.2x |
| `np.nanvar(x)` | 16 | 13.2 µs | 59.7 ns | 221x |
| | 4,096 | 25.5 µs | 1.5 µs | 17.0x |
| | 1,048,576 | 5.52 ms | 388 µs | 14.2x |
| `np.nanstd(x)` | 16 | 13.7 µs | 61.9 ns | 221x |
| | 4,096 | 26.4 µs | 1.5 µs | 17.6x |
| | 1,048,576 | 6.91 ms | 387 µs | 17.9x |
| `np.nanstd(x, ddof=1)` | 16 | 13.9 µs | 102 ns | 136x |
| | 4,096 | 26.2 µs | 1.54 µs | 17.0x |
| | 1,048,576 | 5.69 ms | 383 µs | 14.9x |

NumPy's figures at a million elements are about three times those issue 214 measured on a quieter machine (796 µs for `np.nanmean`, 2,123 µs for `np.nanstd`), while the kernels' are the judge's: against the issue's NumPy figures the calls are 4.2x (`np.nanmean`) and 5.5x (`np.nanstd`) faster at a million elements, about 12x and 14x at 4,096 and 120x to 200x at 16. Those are the figures the user pages quote. On the Intel Core i5-14600KF, by `uv run delivery time` at a load average of about 9 with a tenth of the elements NaN, `np.nanmean(x)` is 122x faster than NumPy at 16 elements, 27x at 4,096 and 20x at 1,048,576 (38 ns, 333 ns and 126 µs), and `np.nanstd(x)` 244x, 30x and 20x (46.3 ns, 716 ns and 249 µs); NumPy's copies cost more there, 2.56 ms and 4.92 ms at a million elements. `np.nanstd(x, ddof=1)` at 16 elements pays for the keyword and the timing harness's `lambda`. A float32 call, left to NumPy, cost -4% to +13% in these runs, within the noise of the load.

## Left open

- **Along an axis.** `np.nanmean(m, axis=-1)` on a C-ordered matrix sums each row from +0.0 in NumPy's pairwise order, so it is the kernel once per row and a division per row, with the warnings per row. `axis=0` of a C-ordered matrix adds the rows one after another per column, another order, and needs kernels of its own.
- **`dtype=np.float64`, `keepdims=True`, `out=`.** Each changes only the type or shape of the result, not the arithmetic, and is NumPy's for now.
- **float32**, whose sum NumPy makes in float32 in the same order (`sum_f32`).
