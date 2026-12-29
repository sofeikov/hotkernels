# `np.quantile`, `np.percentile` and bottleneck's `nanmedian` of a large `float64` array

A short design note for the rest of [issue 220](https://github.com/sofeikov/hotkernels/issues/220), written with the code. The `np.median` part is [median-large-design.md](median-large-design.md): an exact selection on the bits of the elements, in the binding. This note extends that selection to the other three calls the issue found: `np.quantile` and `np.percentile` by NumPy's default method, which `pd.qcut` and `Series.quantile` call (6.8% of `pandas_sales`), and bottleneck's `nanmedian`, which Astropy's sigma clipping calls (15.4% of `astropy_timeseries`; [applications-second-findings.md](applications-second-findings.md)). It says what NumPy and bottleneck compute, why the binding's result is theirs bit for bit, which calls are taken, and what was measured.

Every figure is ARM64's, measured on an Apple M1 Pro with NumPy 2.5.5 and bottleneck 1.6.1, from Python. The machine was busy while they were taken (load averages of 9 to 12; the machine also hosts the project's CI runners), so the ratios are what to read. No x86-64 figure has been taken; `delivery check` runs there in CI.

## Summary

- **Served.** `np.quantile(x, q)` and `np.percentile(x, q)` with the default method, `'linear'`, on a contiguous float64 array of any shape with no NaN, `q` a number, a float64 array of at most one dimension or a list or tuple of numbers; `axis` None, or naming an axis when every other axis has length 1, which is how pandas calls it on a `(1, n)` block; `method="linear"` by keyword. And `bn.nanmedian(a)` and `bn.nanmedian(a, axis=None)` on a contiguous float64 array of any shape, NaNs left out as bottleneck leaves them out.
- **How.** The elements whose ranks neighbour each quantile are found by `np.median`'s selection, extended to many ranks at once: one count of the elements by their top varying bits, then one copy of every digit that holds a wanted rank, each to a run of its own, and the selection goes on within each run. The array is read three times, however many quantiles are asked for. NumPy's arithmetic on the neighbours (`_get_indexes`, `_get_gamma`, `_lerp`) is then done in NumPy's order, one operation at a time, and bottleneck's `0.5 * (upper + lower)` in bottleneck's.
- **Exact.** A quantile by the linear method is a function of the sorted values alone, and so is bottleneck's median of the numbers. The selection finds the same elements by construction; the arithmetic after it is the same operations on the same operands. The calls where that would not give the same bits, or where NumPy would warn, go to NumPy or bottleneck: an array holding a NaN (for `np.quantile`), an interpolation that raises a flag NumPy reports, and a zero beside zeros of both signs, whose sign is the partition's choice.
- **Speed.** At 1,048,576 normally distributed elements, from Python: `np.quantile(x, deciles)` 8.4x faster (24.0 ms to 2.87 ms), `np.percentile(x, 50)` 8.7x (10.5 ms to 1.20 ms), `bn.nanmedian(x)` 8.4x (10.3 ms to 1.23 ms); on a 1,024 × 1,024 image 6.7x, 10.0x and 6.5x. Short arrays gain most, from NumPy's Python: `np.percentile(x, 50)` of 16 elements 19.8x. See [Measurements](#measurements).
- **Data nearly in order** ([issue 231](https://github.com/sofeikov/hotkernels/issues/231)), where `np.median` was 0.74x: none of the three is slower than NumPy or bottleneck on that shape. `np.quantile(x, deciles)` is 5.9x, `np.percentile(x, 50)` 2.8x, `bn.nanmedian(x)` 1.23x, and about 3x since `np.median` and it select such data from a band ([median-large-design.md](median-large-design.md#data-nearly-in-order)). See [Data nearly in order](#data-nearly-in-order).
- **Left for later:** other methods, `axis` along rows, `out` and `overwrite_input`; NumPy's own `np.nanquantile`, `np.nanpercentile` and `np.nanmedian`; `bn.nanmedian` along an axis.

## How NumPy computes a quantile

From `numpy/lib/_function_base_impl.py` in NumPy 2.5.5:

1. `np.quantile(a, q, axis=None, out=None, overwrite_input=False, method="linear", keepdims=False, *, weights=None)` converts `q` with `np.asanyarray`, checks it lies in [0, 1] (`_quantile_is_valid`, which a NaN fails) and calls `_quantile_unchecked`, then `_ureduce`, then `_quantile_ureduce_func`, which flattens a copy for `axis=None` and calls `_quantile`. `np.percentile` first divides `q` by 100 with `np.true_divide(q, 100)` and checks the quotient.
2. `_quantile` computes the *virtual index* of each quantile, `(n - 1) * q`, with `n` a Python int, which NumPy converts to float64 before it multiplies.
3. If the virtual indexes are integers, which happens only when `q` itself was (`np.quantile(x, 1)`, `np.quantile(x, [0, 1])`), it partitions and takes the elements at those ranks: no arithmetic.
4. Otherwise `_get_indexes` takes the floor of each virtual index and the next rank, except that a virtual index at or beyond `n - 1` gives -1 for both, the last element. It partitions a copy at those ranks (and at 0 and -1), and takes `previous` and `next`, the elements at them.
5. `_get_gamma` computes the weight `virtual - previous_index`, where `previous_index` is the integer from step 4: -1 at the end, and the floor otherwise. In NumPy 2.6.0 it changed to `virtual - np.floor(virtual)`.
6. `_lerp(a, b, t)` computes `diff = b - a`, `lerp = a + diff * t`, and `b - diff * (1 - t)` in place of it where `t >= 0.5`. Each is one ufunc call, so each rounds separately; the product `diff * (1 - t)` is computed for every quantile, used or not.
7. If the last element of the partition is a NaN, the result is replaced by it.

The result is an `np.float64` for one quantile, given as a number or a zero-dimensional array, or a new float64 array of `q`'s shape followed by the axes of length 1 that an `axis` keeps. `weak_q`, which NumPy sets for a Python `q`, only changes the result's type for float32 input. `method="linear"` given by keyword is the same call as the default.

So the result depends on the sorted values and on `q`, and on nothing else: the elements at two ranks, then fixed arithmetic. Three details of that arithmetic decide bits, and the binding follows each:

- **The weight at the end is the virtual index plus one in NumPy ≤ 2.5,** since NumPy's `previous_index` there is -1. With `a` and `b` the same element, `diff` is 0 and the result is `b - 0 * (1 - t)`, which for a largest element of -0.0 is +0.0. In NumPy 2.6.0, `_get_gamma` subtracts `np.floor(virtual)` instead, so `virtual` at `n - 1` gives `+0.0` (under 0.5), and `a + 0 * 0` for `a = -0.0` is `+0.0`.
- **The weight subtracts an integer in NumPy ≤ 2.5.** A `q` of -0.0, which `_quantile_is_valid` accepts, gives a virtual index of -0.0, a floor index of 0, and a weight of -0.0 - 0 = -0.0. With `a` = -0.0, `a + diff * -0.0` is -0.0 where a weight of +0.0 gives +0.0. In NumPy 2.6.0, `-0.0 - np.floor(-0.0)` is `+0.0`, giving `+0.0`. `prepare_quantile` and `prepare_percentile` probe `np.quantile(np.array([-0.0]), 0.0)` / `np.percentile(np.array([-0.0]), 0.0)` at install time to select the matching formula.
- **No fused multiply-add.** `a + diff * t` is two roundings in NumPy. The binding computes each operation in a statement of its own, which clang does not fuse unless asked to and gcc does not fuse under `-std=c11`; the function also says `#pragma clang fp contract(off)`.

## How bottleneck computes `nanmedian`

From `bottleneck/src/reduce_template.c` of bottleneck 1.6.1, `nanmedian_all_float64` for `axis=None` (and for any axis of a one-dimensional array):

1. Copy every element that equals itself, that is every number, to a buffer, in memory order (`INIT_ALL_RAVEL_ANY_ORDER`, so a non-contiguous array is copied first).
2. If none is left, the result is `BN_NAN`, a float quiet NaN widened to double: the bits `0x7ff8000000000000`. No warning.
3. Otherwise partition the buffer around rank `k = m / 2` with Wirth's selection, and for an odd count `m` return the element there; for an even count, return `0.5 * (B[k] + amax)`, where `amax` is the largest element below rank `k`, the element of rank `k - 1`.
4. Return it as a Python `float`. bottleneck reads no floating-point flag, so a sum that overflows, or infinities of both signs, give their IEEE result silently.

So the result is a function of the sorted numbers too. `0.5 * s` and `s / 2` are the same correctly rounded value, and the sum is commutative, so the binding's `0.5 * (upper + lower)` gives bottleneck's bits for any two numbers, NaN from infinities of both signs included, which both compute on the same processor.

## Where the calls are caught

`np.quantile` and `np.percentile` are function objects of the type the function hook already changes, so each gets a hook, `function.quantile` and `function.percentile`, in front of NumPy's whole Python function. They take a call when all of these hold, and pass every other call to NumPy unchanged:

- The array and `q` by position; `axis` by position or keyword; `method` by keyword. Any other argument, even at its default, is NumPy's: `out`, `overwrite_input` (which lets NumPy reorder the caller's array), `keepdims`, `weights`, `a=` and `q=` by keyword.
- The array is exactly an `ndarray` of float64 in native byte order, C-contiguous, of any number of dimensions, with at least one element and fewer than 2^32.
- `axis` is absent or None; or a Python int naming an axis when every other axis has length 1. Then the values are the same multiset as the flattened array's, and NumPy keeps the other axes of length 1 in the result: `np.quantile(values, deciles, axis=1)` on a `(1, n)` block, which is how pandas' `Series.quantile` and `pd.qcut` call it, returns shape `(11, 1)`. A tuple, a NumPy integer and a bool are NumPy's.
- `method` is absent or exactly the string `"linear"`.
- `q` is a Python float, an `np.float64`, a Python int (not a bool), a float64 array of zero or one dimension, C-contiguous, in native byte order, or a list or tuple of Python floats, ints and `np.float64`; 1 to 4,096 quantiles. For `np.quantile` an int is 0 or 1, and a sequence of ints only takes the elements of rank 0 and `n - 1`, as NumPy does for an integer `q`; for `np.percentile` an int is 0 to 100. After `np.percentile`'s division each is in [0, 1]. Other types (an int64 or float32 array, `np.int64`, `np.float32`, nested lists) are NumPy's: they change the type NumPy computes the index in, or are rare.
- No quantile is subnormal, nor, for `np.percentile`, is the quotient the smallest normal number: `(n - 1) * q`, or the division, could underflow, which NumPy reports under `np.errstate(under="raise")`. A quotient equal to the smallest normal number may have been tiny before rounding, which is when some processors detect underflow.
- The array holds no NaN (found in the first read of the selection, with integer operations, so a signalling NaN raises no flag).
- No operation of the interpolation raises a flag NumPy reports: a difference or sum that is a NaN or overflows (an infinite neighbour always does one or the other), or a product that is tiny, or zero, from two non-zero finite factors. NumPy warns or raises for those by `np.errstate`; the call is NumPy's, which then warns as it always did. A tiny product that is exact raises nothing in NumPy, but it is left to NumPy all the same: telling it from an inexact one is not worth the code.
- No neighbour is a zero when the array holds zeros of both signs: NumPy's partition treats the two as equal, and which one it leaves at a rank is its own.

The result is an `np.float64` from `hk_scalar` for one quantile of the whole array, or a new C-ordered float64 array of `q`'s shape followed by the kept axes of length 1. Calls taken are counted under `quantile_f64` and `percentile_f64`, rows marked C in `report()`; calls not taken under the operations `quantile` and `percentile`.

`bn.nanmedian` is a C function of `bottleneck.reduce` of the kind the four bottleneck hooks already change ([bottleneck-design.md](bottleneck-design.md)), so it gets a fifth, `bottleneck.nanmedian`, applied, waited for and left out by `install(bottleneck=False)` as they are. It takes a call when:

- `a` and `axis` are given by position or keyword, and nothing else, as bottleneck's own parser allows; `axis` absent or None.
- `a` is exactly an `ndarray` of float64 in native byte order, C-contiguous, of any number of dimensions, with at least one element and fewer than 2^32.
- The middle numbers are not a zero when the numbers hold zeros of both signs.

An `axis` that names an axis, even of a one-dimensional array, which bottleneck reduces whole, is bottleneck's. The result is a Python float, counted under `nanmedian_f64`; a call not taken is counted under `bn.nanmedian` and goes on to bottleneck's `tp_call`.

## The selection of many ranks

The quantiles ask for up to two ranks each. They are gathered, sorted and made distinct, and found together:

1. **Range.** `median_scan`, unchanged: the smallest and largest key, whether the array is in order, and now which way. An array in order, ascending or descending, has the element of each rank at a known place, which is read directly. A NaN sends the call to NumPy.
2. **Count.** `median_count`, unchanged: the elements counted by the eleven bits below the bits all keys share, into eight sets of counters for 4,096 elements or more.
3. **Groups.** The ranks are walked up the counters once, since they are ascending: each digit that holds one or more ranks is a *group*, with its size and the count of elements below it.
4. **Gather.** With one group, its elements are copied as `np.median` copies them (`median_gather`). With several, one read of the set copies the elements of every group's digit to a run of its own in one buffer (`quantile_gather`): each element is written to its digit's next place, and the elements of other digits to one place past the runs, which is overwritten, so there is no branch on the elements. Consecutive elements of one digit, as in data nearly in order, would each wait for the place the one before stored; so, as the count puts element `i` of a block of eight into set `i`, each run is split into eight parts of the lengths the sets counted, and element `i` goes to part `i`, whose place advances independently.
5. **Recurse.** Each run is a set of its own, whose keys share eleven more bits: its range, then the same steps, for the ranks it holds less the elements below it. A set whose keys are all equal is its own answer, and one of at most 64 keys is sorted. Each level leaves eleven fewer varying bits, so there are at most six.

On normally distributed values the digits are the sign and the top of the exponent, and the deciles fall in four of them, which hold about 80% of the elements: the gather copies most of the array once, and the second level counts it again, where the median's single digit near zero holds a few hundred. That is why the deciles cost about twice the median here (2.87 ms against 1.20 ms at a million elements).

**`nanmedian`.** Without a NaN, the array's two middle elements are found by `median_select`, unchanged. With one, which the first read finds, the numbers' keys are copied to a buffer (a branchless compaction: each key is stored at the next free place, which advances only past a number) and `median_select_set`, the median's selection after its first read, runs on the buffer for the middle ranks of their count. That is one more read and a write of the array, against bottleneck's copy of the numbers, which it always makes.

**A writer meanwhile.** The interpreter lock is released from 8,192 elements, as for the median, without copying the array. Everything the median's selection guarantees holds: counts are masked to their counters, a walk over the counters ends inside them, and a gather that does not get exactly what the count said reports it. The gather of several digits writes each element to `min(next, end)` of its run's part, so a part that overflows writes into its neighbour or past the runs, never out of the buffer, and a part that does not end exactly at its end sends the call to NumPy. The compaction writes no further than the element it reads.

**Memory.** 64 KB of counters and 8 KB of digit-to-run table, a buffer as long as the digits that hold the ranks (at most eight bytes an element, about 80% of the array for deciles of normal data), and for `nanmedian` with a NaN a copy of the numbers' keys, where bottleneck always copies them. NumPy's `np.quantile` copies the whole array.

## Exactness

**The ranks.** For each quantile the binding computes NumPy's virtual index `(double)(n - 1) * q` and its floor, or the last rank, as `_get_indexes` does; the selection then returns the key of the element of each rank in ascending order of keys, by integer counting and copying alone, every element counted once whatever its value. Keys order the numbers as NumPy's partition does, except that -0.0 is below +0.0 where NumPy has them equal; for a neighbour that is not a zero, the element at the rank is the same number either way, and a neighbour that is a zero is left to NumPy when the other sign is present.

**The arithmetic.** The binding performs every operation of `_get_gamma` and `_lerp` in NumPy's order on the same float64 operands: the weight as `virtual - (double)previous_index` on NumPy ≤ 2.5 or `virtual - floor(virtual)` on NumPy 2.6+ (selected by the install-time probe), `b - a`, `(b - a) * t`, `a + (b - a) * t`, `1 - t`, `(b - a) * (1 - t)` and, for `t >= 0.5`, `b - (b - a) * (1 - t)`. IEEE arithmetic in round-to-nearest gives one result for each, so the result has NumPy's bits. The flags NumPy would report are recognised from the numbers, not read from the status register, as for the median; the inexact flag the arithmetic raises, which NumPy's loops leave clear, is cleared afterwards. For `np.percentile` the division by 100 is NumPy's `true_divide` of the same operands.

**`nanmedian`.** The two keys are those of the numbers of rank `(m - 1) / 2` and `m / 2`, which bottleneck's `B[k]` and `amax` are; for an odd count the same element twice. The sum and the product by 0.5 are bottleneck's. bottleneck's partition of equal zeros of both signs is the one choice the binding does not reproduce, and those calls are bottleneck's.

`delivery check` holds all of this against NumPy and bottleneck on the same arrays, with cases for every value class of the judge at sizes on either side of each threshold of the selection, the large arrays of the median's cases and three more shapes, every guard above on either side, every form of `q` and every spelling.

## Measurements

From Python, the minimum of seven calls in each of three alternating rounds, plain against installed, 1,048,576 elements unless the row says otherwise; Apple M1 Pro, NumPy 2.5.5, bottleneck 1.6.1; load average 9 to 12. `deciles` is `np.linspace(0.1, 0.9, 9)`.

| Data | `np.quantile(x, deciles)` | `np.percentile(x, 50)` | `bn.nanmedian(x)` |
|---|---|---|---|
| normal | 8.39x (24.0 ms to 2.87 ms) | 8.72x (10.5 ms to 1.20 ms) | 8.37x (10.3 ms to 1.23 ms) |
| normal, 1,024 × 1,024 | 6.65x (20.2 ms to 3.03 ms) | 9.98x (12.3 ms to 1.23 ms) | 6.52x (9.20 ms to 1.41 ms) |
| sky: `normal(100, 5)`, 2% stars | 11.1x (22.8 ms to 2.04 ms) | 7.74x | 8.03x |
| lognormal | 7.19x | 7.13x | 6.40x |
| ten whole numbers | 5.55x | 6.39x | 4.56x |
| ascending | 3.99x (2.77 ms to 0.69 ms) | 2.85x | 1.94x |
| ascending plus `normal(0, 0.01)` | 5.90x (18.1 ms to 3.06 ms) | 2.78x (3.59 ms to 1.29 ms) | 1.23x (1.59 ms to 1.29 ms) |
| `sin(0.001 i)` | 1.91x (5.98 ms to 3.13 ms) | 1.62x | 1.55x |
| normal, 10% NaN | | | 5.19x (10.0 ms to 1.93 ms) |

Through `uv run delivery time`, which gains a row for each of the first two (normally distributed values, load average 9 to 10):

| Statement | 16 | 4,096 | 1,048,576 |
|---|---|---|---|
| `np.quantile(x, deciles)` | 12.7x (21.1 µs to 1.66 µs) | 3.56x (87.1 µs to 24.5 µs) | 7.24x (23.4 ms to 3.24 ms) |
| `np.percentile(x, 50)` | 19.8x (17.9 µs to 905 ns) | 6.48x (46.7 µs to 7.2 µs) | 7.90x (10.3 ms to 1.31 ms) |

**How the gather of several digits was chosen.** With one place per digit, the deciles of the data nearly in order took 4.25 ms and of the smooth curve 4.42 ms, against 2.97 ms on normal data, at a load average near 90: consecutive elements of one digit waited for one another's store. With a place per set of the count, as above, they took 3.05 ms and 3.13 ms, and normal data was unchanged.

## Data nearly in order

[Issue 231](https://github.com/sofeikov/hotkernels/issues/231) found `np.median` 0.74x NumPy's speed on a million sorted elements with noise of `normal(0, 0.01)` added, where NumPy's `introselect` finds good pivots and the selection reads the array three times. Measured on the same shape at a million elements, in the table above: `np.quantile(x, deciles)` 5.90x, `np.percentile(x, 50)` 2.78x and `bn.nanmedian(x)` 1.23x. None of the three loses there, for two reasons. NumPy's quantile and percentile partition at more ranks than the median (both ends as well, for its NaN check, and every neighbour), and on this data each costs it about another read: 3.6 ms for one percentile, where `np.median` took 0.9 ms. bottleneck's partition is Wirth's selection, which has no median-of-three pivot and takes 1.6 ms. The selection's cost is the same three reads as on any data, 1.3 ms. `np.median` itself on this shape was unchanged by this note. Since then a sample read first sends data in order at its scale to a band of values around the middle, read once ([median-large-design.md](median-large-design.md#data-nearly-in-order)): `np.median` is 1.56x NumPy on this shape, and `bn.nanmedian`, which calls the same selection when the array holds no NaN, 3.04x bottleneck (1.81 ms to 0.60 ms, load average 6.5). `np.quantile` and `np.percentile` do not take the band: they select several ranks at once, and on this shape they were already well ahead.

## Left for later

- **Other methods, `axis` along rows, `out`, `overwrite_input`, `keepdims` and `weights`.** The discontinuous methods are a function of the sorted values too; `axis` along the rows of a matrix is one selection per row.
- **NumPy's own `np.nanquantile`, `np.nanpercentile` and `np.nanmedian`**, which reach `_quantile` without the hooked functions.
- **`bn.nanmedian` along an axis.**
- **pandas' `Series.quantile` of a Series with a missing value** calls `np.quantile` on the numbers one row at a time (`_nanquantile_1d`), which is served; without one, on the `(1, n)` block, which is served too. `pd.qcut` passes the bin edges on to `np.searchsorted` as a pandas `Index`, which stays NumPy's ([#225](https://github.com/sofeikov/hotkernels/issues/225)).
- **x86-64 speed** has not been measured; the selection is the median's portable C.
