# `np.median` of a large `float64` array

This began as a proposal, written before the code, and is now built. Where the building departed from it, [What changed in the building](#what-changed-in-the-building) says so, and [Status](#status) holds the result against the exit criterion. [Data nearly in order](#data-nearly-in-order) was added later, for [issue 231](https://github.com/sofeikov/hotkernels/issues/231). It answers the `np.median` part of [issue 220](https://github.com/sofeikov/hotkernels/issues/220), found by the second applications study ([applications-second-findings.md](applications-second-findings.md)): in `astropy_timeseries`, NumPy's `introselect` under `np.median` is 17.6% of the program on the large size, and bottleneck's `nanmedian` another 15.9%.

Every figure here is ARM64's, measured on an Apple M1 Pro with NumPy 2.5.5, from Python. The machine also hosts the project's CI runners, so the load average is given with each table; the ratios are what to read.

## Summary

- **hotkernels answers `np.median(x)` only up to 128 elements** today, with a loop of the binding's own that sorts a copy on the stack (`median_f64`, [delivery-design.md](delivery-design.md#calling-the-kernel-above-numpys-wrapper)). Above that NumPy partitions a copy with `introselect`: 10.1 ms on 1,048,576 normally distributed elements, where `np.mean` takes 0.19 ms.
- **Extend the same loop to arrays of any size** with an exact selection on the bits of the elements: map each double to an order-preserving 64-bit integer key, count the keys by the eleven bits below the bits they all share, keep only the elements of the digit that holds the middle, and go on among those. That is three reads of the array and work on a small buffer.
- **A throwaway probe of the selection, in C called from Python**, took 1.14 ms on the same million elements: 8.8x. On an astronomical image like Astropy's it was 7.0x, on ten distinct whole numbers 4.8x. It gave NumPy's answer bit for bit on every array it was tried on.
- **On data already in order NumPy is fast too,** about 1 ms at a million elements, because `introselect` picks good pivots there; the probe is level with it (0.8x to 1.3x). This is the one place the proposal does not gain. The built selection answered data exactly in order by a test of order in its first read, and was still 0.74x on sorted data with a little noise; a sample read first now sends data in order at its scale to a band of values around the middle, read once ([Data nearly in order](#data-nearly-in-order)): 1.56x on that shape.
- **The same call and guards, one more spelling.** `np.median(x)` and now `np.median(x, axis=None)`, which Astropy writes, on an exactly-`ndarray` contiguous float64 array of any shape and at least one element, with no NaN. A mean of the two middle elements that NumPy would warn about, and a zero median beside a negative zero, go to NumPy as today.
- **Memory: 64 KB of counters and a buffer of the candidates,** at most eight bytes an element and usually under a few per cent of that, where NumPy's own call copies the whole array. A call that cannot get it goes to NumPy. The interpreter lock is released from 8,192 elements; the selection is written so that a thread writing the array meanwhile cannot make it write outside its buffers.
- **Left for later:** bottleneck's `nanmedian` and `np.quantile`/`np.percentile`, the other two parts of #220, since built on this selection ([quantile-design.md](quantile-design.md)), and `np.median` along an axis.

## What is slow today

From Python, NumPy 2.5.5, minimum of seven batches, normally distributed values unless the row says otherwise; load average 2.9:

| Elements | `np.median(x)` | `np.mean(x)` | `np.sort(x)` |
|---|---|---|---|
| 1,000 | 7.5 µs | 1.6 µs | |
| 100,000 | 916 µs | 20.4 µs | |
| 1,048,576 | 10.1 ms | 0.19 ms | 37.7 ms |
| 1,048,576, `normal(100, 5)` with 2% bright stars | 9.4 ms | 0.19 ms | |
| 1,048,576, ascending | 1.12 ms | 0.19 ms | |

## How NumPy answers it

From `numpy/lib/_function_base_impl.py`, the same in 2.3, 2.4 and 2.5:

1. `np.median(a, axis=None, out=None, overwrite_input=False, keepdims=False)` is a function object made by `array_function_dispatch`, which the function hook already changes. It calls `_ureduce`, which calls `_median`.
2. `_median` sets the partition indexes: `[n//2 - 1, n//2]` for an even count, `[(n-1)//2]` for an odd one, and for a float array also `-1`, so that a NaN, which sorts last, is found at the end.
3. Without `overwrite_input` it calls `np.partition(a, kth)` with `axis=None`, which flattens the array into a new copy and partitions the copy with `introselect`.
4. It takes `np.mean` of the middle one or two elements, and `_median_nancheck` replaces the result with NaN, and warns, if the last element of the partition is a NaN.

So the result is a function of the values alone: the middle element of the sorted values, or NumPy's mean of the two middle ones, `(a + b) / 2` computed by `np.add.reduce` and a true division. Any algorithm that finds the same two values gives the same bits, provided the arithmetic after it is NumPy's. The short-array loop already relies on this, and its guards (below) are the cases where that arithmetic raises a flag NumPy would report, or where NumPy's own partition decides which of two zeros, equal as numbers, it returns.

`np.median(x)` and `np.median(x, axis=None)` are the same call: `axis` defaults to None.

## What Astropy calls

In `astropy_timeseries` the large medians come from `astropy.stats` 8.0.3:

| Caller | Call | Array |
|---|---|---|
| `biweight_location`, `biweight_scale` | `median_func(data, axis=axis)`, where `median_func` is `np.median` for an ndarray without `ignore_nan`, and `axis=None` is passed by keyword | each 1,024 × 1,024 float64 image, contiguous |
| `median_absolute_deviation`, which both call | `func(data, axis=axis)` and `func(np.abs(data - data_median), axis=axis)`, with `func` `np.median` and `axis=None` by keyword | the image, and its absolute deviations |
| `mad_std` of each light curve | the same, through `median_absolute_deviation` | 5,000 float64 |

So every one is spelt with `axis=None`, which the hook does not take today even on 128 elements. With bottleneck installed, as here, `median_absolute_deviation` does not pass `overwrite_input=True`; without bottleneck it does, and that spelling stays NumPy's (below). `sigma_clipped_stats` calls bottleneck's `nanmedian`, which is not `np.median` and is out of scope.

## Where the call is caught

The existing function hook on `np.median`, `call_median` in `hook_function.c`. It takes a call when all of these hold, and passes every other call to NumPy unchanged:

- The arguments are the array alone, by position, or the array by position and `axis` as `None`, by position or by keyword. `a=` by keyword, any other `axis`, `out`, `overwrite_input` and `keepdims`, even at their defaults, are NumPy's. `overwrite_input=True` in particular lets NumPy reorder the caller's array, which a call answered here would not do, and the caller can see the difference.
- The array is exactly an `ndarray` of float64 in native byte order, C-contiguous, of any number of dimensions (NumPy flattens it), with at least one element and fewer than 2^32 (the selection counts in 32 bits).
- It holds no NaN.
- The mean of the two middle elements raises no flag NumPy reports (`median_raises`, unchanged): a sum that overflows, infinities of both signs, or a half that underflows. NumPy warns or raises for those by `np.errstate`.
- The median is not a zero in an array holding a negative zero (`median_has_negative_zero`, unchanged): which zero NumPy's partition leaves in the middle depends on where it moves equal elements.

Up to 128 elements the middle elements are found as today, by sorting a copy on the stack; the limit is to be timed again against the selection. Above it, by the selection below. Either way the result is the middle element, or the two added and divided by two in NumPy's order with the precision flag cleared afterwards, as an `np.float64` from `hk_scalar`, and the call is counted under `median_f64`. Every call not taken, for whatever reason, is counted by `hk_pass(HK_OP_MEDIAN)` as today, so `report()` keeps its one row, `np.median` on float64, `C`, `exact`.

## The selection

**Keys.** For the bits `b` of a double, the key is `b` with every bit flipped when the sign bit is set, and with only the sign bit set otherwise. As unsigned integers the keys are in the order of the numbers: `-inf` lowest, `+inf` highest, `-0.0` just below `+0.0`, and the NaNs beyond the infinities. That is the order NumPy's partition uses for everything but the two zeros, which compare equal there; a zero median beside a negative zero is NumPy's anyway, and for any other median the order of the zeros between themselves does not change which values are in the middle. The argsort kernels order floats by the same key ([sort-design.md](sort-design.md)).

**Passes.**

1. **Range.** One read of the array for the smallest and the largest key, in vectors (two lanes of 64 bits on ARM64, four on x86-64), with no branch on the data. A key below that of `-inf` or above that of `+inf` is a NaN, and the call is NumPy's: found with integer operations, so a signalling NaN raises no flag.
2. **Count.** The bits above the highest bit where the smallest and largest keys differ are the same in every key. The elements are counted by the eleven bits just below them: 2,048 counters of 32 bits. The keys and digits of each block of eight elements are computed in vectors, and the block is counted one element at a time into eight sets of counters, element `i` of the block into set `i`, which are added together afterwards. Real data puts most elements in a few digits, and data in order puts them in one digit at a time; with one set, each increment would wait for the previous one to the same counter. Walking the counters gives the digit that holds each of the two middle ranks.
3. **Gather.** When both ranks fall in one digit, the elements of that digit are copied, as keys, to a buffer as long as its count. A sparse digit is gathered by testing a block's digits in vectors and looking at its elements only when one of them is in the digit; a dense one (more than one element in 64) by a compaction without a branch, which would otherwise be mispredicted on every other element. The selection goes on among the candidates, whose keys share eleven more bits: their range, a count, a gather in place. Each round removes eleven varying bits, so there are at most six.
4. **Finish.** A set whose keys are all equal is its own answer, and one of at most 64 keys is sorted by insertion. When the two ranks of an even count fall in two digits, the lower is the largest key in its digit and the upper the smallest in its, which one more read of the set finds.

The keys are turned back into doubles, and the arithmetic after them is the short-array loop's.

On normally distributed values the digit that holds the middle has a few hundred of a million elements, so the array is read three times (range, count, gather) and the rest is noise. Data in one binade is the hard case for top bits, and the range is what handles it: on `normal(100, 5)`, Astropy's background, the smallest and largest keys share the sign and most of the exponent, so the eleven bits counted are the low bits of the exponent and the top of the fraction. A few whole numbers are the hard case for the range: on 0 to 9 the digit is the exponent, and the middle digit holds four of the ten values, gathered densely and counted once more. An array whose elements are all equal stops after the range. Nothing depends on the order of the elements except the cost of the counting, which the eight sets keep level.

**Exactness.** The two keys found are those of the elements of rank `(n-1)//2` and `n//2` in ascending order, by construction: every step after the range is integer counting and copying, and every element is counted once whatever its value. The result is then made by the same operations as NumPy's mean of them.

**Memory.** The counters, 8 × 2,048 × 4 bytes = 64 KB, and the buffer of candidates, eight bytes for each element of the middle digit after the first count, plus a block: a few hundred elements on normal data, 4% on the image, 40% on ten whole numbers, and at most every element. Both come from `malloc`; NumPy's own call allocates a copy of the whole array, so a call that fits NumPy fits this. A call whose memory cannot be had is NumPy's. Below 4,096 elements one set of counters is used, as clearing 64 KB would cost more than the sets save.

**The interpreter lock.** The argsort hook copies its array with the lock held and sorts the copy without it, because its kernel sizes its buckets from one read and fills them on another: an array changed in between would make it write outside its buffers. The selection is written so that this cannot happen: every count is masked to its 2,048 counters; the walk over the counters ends inside them, because the counts add up to the number of elements whatever their values; and the gather stops at the capacity its count gave, plus at most a block of slack in the buffer, and reports a difference, which sends the call to NumPy. The buffer of candidates is the binding's own, which nobody else writes. So the array is not copied, and the lock is released from 8,192 elements (`HK_NOGIL_MIN_N`), as the other loops over large arrays do. A thread that writes the array while it is read gets a meaningless median, as it would from NumPy's partition of a copy taken while it wrote.

## The probe

A stand-in of the selection above, in C (`clang -O2`), called from Python through `ctypes` on the array's buffer, against `np.median(x)` on the same array; minimum of seven batches each; load average 2 to 4. It differs from the design in one detail: the range is taken by comparing the doubles as numbers, with a zero at either end widened to both zeros.

| Data | Elements | `np.median(x)` | Probe | Faster by |
|---|---|---|---|---|
| normal | 1,000 | 8 µs | 3 µs | 2.3x |
| normal | 100,000 | 922 µs | 112 µs | 8.2x |
| normal | 1,048,576 | 10.1 ms | 1.14 ms | 8.8x |
| `normal(100, 5)` | 1,048,576 | 8.4 ms | 1.14 ms | 7.3x |
| sky: `normal(100, 5)`, 2% stars `+ exponential(500)` | 1,048,576 | 9.2 ms | 1.32 ms | 7.0x |
| `1e9 + uniform(0, 1)` | 1,048,576 | 10.2 ms | 1.11 ms | 9.2x |
| ten whole numbers | 1,048,576 | 10.1 ms | 2.12 ms | 4.8x |
| ascending | 1,048,576 | 1.13 ms | 1.15 ms | 1.0x |
| descending | 1,048,576 | 1.29 ms | 1.15 ms | 1.1x |
| ascending, 1% of the elements swapped | 1,048,576 | 1.40 ms | 1.14 ms | 1.2x |
| ascending plus `normal(0, 0.01)` | 1,048,576 | 0.89 ms | 1.15 ms | 0.8x |
| `sin(0.001 i)` | 1,048,576 | 1.47 ms | 1.17 ms | 1.3x |
| ascending whole numbers 0 to 999 | 1,048,576 | 1.46 ms | 1.73 ms | 0.8x |
| ascending | 100,000 | 111 µs | 120 µs | 0.9x |
| ascending whole numbers 0 to 999 | 100,000 | 112 µs | 175 µs | 0.6x |

At a million normal elements the three reads take 0.26 ms (range), 0.49 ms (count) and 0.39 ms (gather).

It agreed with `np.median` bit for bit on every array of the table; the first stand-in, below, also on each of the first six kinds at 129, 130, 1,001 and 1,048,577 elements.

**How the parameters were chosen.** An earlier stand-in, with the counting and the gather one element at a time and the range taken on keys, compared digit widths and sets of counters at a million elements (same load):

| Digit bits / sets | normal | `normal(100, 5)` | sky | ascending | ten whole numbers |
|---|---|---|---|---|---|
| 11 / 1 | 2.30 ms | 1.50 ms | 1.92 ms | 3.10 ms | 7.03 ms |
| 11 / 4 | 1.39 ms | 1.36 ms | 1.74 ms | 1.54 ms | 6.01 ms |
| 12 / 4 | 1.37 ms | 1.35 ms | 1.51 ms | 1.55 ms | 4.03 ms |
| 16 / 2 | 1.44 ms | 1.59 ms | 1.47 ms | 2.06 ms | 2.27 ms |
| 16 / 1, the top sixteen bits, no range | 1.50 ms | 4.95 ms | 5.07 ms | 3.10 ms | 2.67 ms |

Without the range, data in one binade puts a third of its elements in the middle digit (the last row). Sixteen-bit digits are best on few distinct values but need 256 KB of counters a set, and at 1,000 elements took 12 to 30 µs, more than NumPy's 7 to 8, for clearing them. Computing the digits in vectors and testing blocks in the gather took the normal case from 1.71 ms to 1.08 ms; eight sets instead of four helped data in order (ascending 1.24 to 1.13 ms); and the dense gather took ten whole numbers from 6.4 ms to 2.2 ms.

**Data in order.** NumPy's `introselect` takes the median of three as its pivot, which on data in order or nearly so is close to the middle at once: it then costs about a read of the array, 0.9 to 1.5 ms at a million elements. The selection costs the same three reads whatever the order. A stand-in that read the array once, choosing its digits from a sample and gathering a window of digits while it counted, was no faster: 0.9 to 1.5 ms at a million, 1.0 to 1.1 ms on data in order, for its single pass did more work per element. So on such data the proposal is about level with NumPy, slower by up to 0.8x in the worst case measured at a million and 0.6x at 100,000.

## Alternatives

| Way | For | Against |
|---|---|---|
| Sort a copy and take the middle | Simple; exact | `np.sort` of a million float64 takes 3.7 times as long as NumPy's median |
| Choose two pivots from a sample and keep the elements between them (Floyd–Rivest) | One read of the array that keeps a small fraction | Its cost and its memory depend on the data: a sample can miss, ties at a pivot need care, and a miss means another read or NumPy's call |
| Radix select on the top sixteen bits | No range pass | Data in one binade puts a third of the elements in one digit; 256 KB of counters a set |
| One read, digits from a sample, a window gathered while counting | One read | Measured no faster, above, and more code |
| **Radix select below the shared bits (proposed)** | A fixed number of reads whatever the data; exact by construction; 64 KB of counters | Level with NumPy on data in order |

## What changes

| Where | Change |
|---|---|
| `hotkernels/src/hotkernels/_binding/hook_function.c` | The selection, and `try_median` and `call_median` taking `axis=None` and arrays above the sort's limit |
| `hotkernels/src/hotkernels/hooks.py` | The `median_f64` probe also on PROBE_N and PROBE_N - 1 elements, the even one as `np.median(x, axis=None)` |
| `delivery/cases.py` | Every value class at every size of the general sweep; large odd and even counts; duplicates; all equal; infinities of one sign and of both; negative zeros at and away from a zero median; subnormals; middle elements whose mean underflows; data in one binade; ascending and descending; two dimensions; `axis=None` by keyword and by position, and the spellings beside it that stay NumPy's; signalling NaNs in a large array |
| `delivery/timing.py` | The `np.median(x)` row has no upper limit |
| Documents | The hook table in `delivery-design.md`, `docsite/pages/start.md`, `hotkernels/README.md`, `README.md`, and the applications findings |

Not a kernel in `kernels/`: like the short-array loop it extends, the selection is control flow over a few small buffers, the same C on both architectures, and is held to NumPy by `delivery check`, which runs on Linux x86-64 in CI too.

## Exit criterion

- `delivery check` passes, with the new cases.
- From Python, `np.median(x)` on 1,048,576 normally distributed float64 is several times faster than NumPy, and faster than NumPy on 1,000.
- `delivery apps --only astropy_timeseries` gives identical results and is faster on the large size.
- `docsite build` succeeds.

## Status

Against the [exit criterion](#exit-criterion), on the Apple M1 Pro with NumPy 2.5.5, at load averages of 1.7 to 3.2:

| # | Criterion | Result |
|---|---|---|
| 1 | `delivery check` passes with the new cases | Met: 236,240 cases in all, 7,137 for `median`, 1,708 of them taken by the loop |
| 2 | Several times faster than NumPy at a million normal elements, and faster at 1,000 | Met. `uv run delivery time --only median`: 50.8x at 16 elements, 2.50x at 4,096, 7.81x at 1,048,576 (9.22 ms to 1.18 ms). Through the same timing code at other sizes, below |
| 3 | `astropy_timeseries` faster on the large size, identical results | Met: 1.14x and 1.17x in two runs (1,512 ms to 1,322 ms, 1,526 ms to 1,305 ms), and 1.07x on the small size (198 ms to 184 ms); every `np.median` call taken |
| 4 | `docsite build` succeeds | Met |

`np.median(x)` from Python on the built code, plain NumPy and `install()` alternating, the minimum of each (`delivery/timing.py`'s `measure`):

| Data | 1,000 | 100,000 | 1,048,576 |
|---|---|---|---|
| normal | 3.96x | 8.24x | 8.91x (10.6 ms to 1.19 ms) |
| sky: `normal(100, 5)`, 2% stars | 3.63x | 7.50x | 6.74x (9.18 ms to 1.36 ms) |
| the sky as 1,024 × 1,024, `np.median(x, axis=None)` | | | 7.14x (9.11 ms to 1.34 ms) |
| ten whole numbers | 2.37x | 4.96x | 5.13x |
| ascending | 9.56x | 1.78x | 1.68x |
| ascending whole numbers 0 to 999 | 9.56x | 1.52x | 1.69x |
| `sin(0.001 i)` | 9.53x | 1.37x | 1.21x |
| ascending plus `normal(0, 0.01)` | 2.18x | 4.28x | **0.74x** (0.90 ms to 1.22 ms); 1.56x since [Data nearly in order](#data-nearly-in-order) |

And on short arrays, where the sort and the selection meet: normal values 11.1x at 64 elements (sorted), 10.3x at 65, 9.0x at 96, 5.5x at 128 and 5.6x at 256 (selected); ten whole numbers 9.6x, 6.7x, 5.4x, 5.0x and 3.6x; descending values 5.5x at 64 and 67x at 65, which is in order. The one call slower than NumPy was the last row of the table: an array nearly in order but not quite, where NumPy's partition is quick and the selection costs its three reads. [Data nearly in order](#data-nearly-in-order) has since answered it.

## What changed in the building

| Proposed | Built | Why |
|---|---|---|
| The range found by one read for the smallest and largest key | The same read also compares each element with the one before it, until it has seen a fall and a rise; an array in order, either way, has its two middle elements at its two middle places, which are read directly | Timed on the built code, data in order lost to NumPy: 0.98x on a million ascending elements and 0.57x to 0.65x on ascending whole numbers, whose first digit is only the exponent. With the test they are 1.68x and 1.69x. On data in no order the test stops within the first block, and the normal case went from 1.12 to 1.19 ms. Ascending and descending need no separate rule: for a median, the two middle places of a descending array hold the same two elements |
| The range by keys (the design), or by comparing doubles (the probe) | By keys | Comparing doubles needs a zero at either end widened to both zeros, which on non-negative data with a zero, as an absolute deviation has, costs the first digit its resolution; and it needs a separate NaN test. The keys give the exact range and the NaN test at once, for about 0.04 ms more at a million elements |
| The sort up to 128 elements, the limit to be timed again | Up to 64, and up to 48 since it was timed on a pool of arrays | On the built code the selection takes about 0.6 µs at any short size; the sort took 0.46 µs at 64 elements, 1.4 µs at 96 and 2.2 µs at 128, on one array; on a pool it is the slower from about 56 ([The sort and the selection on a pool](#the-sort-and-the-selection-on-a-pool)) |
| The `median_f64` probe on PROBE_N and PROBE_N - 1 halves | The same values, shuffled by PROBE_SORT_STEP | Halves in descending order are in order, and would have proved the shortcut rather than the selection. A selection that dropped one from a rank fails the shuffled probe and `install()` leaves the hook off |
| — | Two more spellings stay NumPy's and are checked: `np.median(x, None, None)` and `axis=None` with `keepdims=False` | Only `axis` may accompany the array |

## Data nearly in order

[Issue 231](https://github.com/sofeikov/hotkernels/issues/231): on sorted normal values with `normal(0, 0.01)` added, the built selection was 0.74x NumPy at 1,048,576 elements. Measured again, the loss is not only at a million: 0.75x at 8,192 elements, 0.90x at 32,768 and 0.75x at 131,072. NumPy's `introselect` takes the median of three as its pivot, which on such data is near the middle at once, so its partition costs about one read of the array; the selection reads it three times whatever the order, and its test of order in the first read sees the noise and gives up. The issue asked whether a cheap test could send such arrays to NumPy without costing the common case. Sending them to NumPy would at best make them level with it; the test below sends them instead to a path that reads the array once.

**The test.** From 2,048 elements (`MEDIAN_BAND_MIN_N`), 64 elements are read before anything else, at the middle of each of 64 equal steps through the array (`median_sample_ordered`). Of the 63 steps between consecutive ones, those that fall and those that rise are counted; if the fewer of the two are at most 8, the array counts as in order at the scale of the sample, either way. On sorted data with a little noise the sample is in order, since a step of the sample is wider than the distance the noise moves an element; on values in no order about half the steps fall, and so on a random walk, on a slow drift under noise of its own size, and on a smooth curve that rises and falls (`sin(0.001 i)`: 30 or 31 of 63). The 64 reads are all it costs a call that fails it: on normally distributed values, the image, ten whole numbers, the smooth curve and a random walk the selection's time was within 1.5% of what it was without the test, either way, in runs of fifteen rounds.

**The band.** The sample is sorted, and the keys of its elements two beyond the two middle ones, the 30th and the 35th of 64, bound a band of values about five steps of the sample wide, with each middle rank about two and a half steps inside it. One read of the array (`median_band`) finds whether it holds a NaN, counts the elements whose key is below the band, and copies the keys of those in it to a buffer; the keys of a block of eight are computed and compared in vectors, and a block is looked at element by element only when one of them is in the band, which on such data happens in a few runs of blocks. If the count below and the count in the band say both middle ranks are in it, they are found among the band's keys: read at their places when the band, copied in the array's order, is itself in order, as it is when the array is; otherwise by the radix selection, run on the band (`median_select_band`). If not, because the sample misled or more than a quarter of the array fell in the band (many equal values in the middle), the selection runs as before, having spent one more read.

**Exactness.** The band is a range of keys, so the elements below it, in it and above it are the array's in three ranges of order, and the element of rank `r` is in the band exactly when the count below is at most `r` and the count below and in the band is above it; it is then the element of rank `r` minus the count below in the band. The sample only chooses the band; a wrong choice costs time, never the result. The arithmetic after is unchanged. The zeros are as before: a negative zero is below a positive one by key, which changes no median that is not a zero, and a zero median beside a negative zero is NumPy's.

**A writer meanwhile.** The band's buffer holds a quarter of the array's elements plus a block. A block copies at most eight keys, the count is checked after each, and copying stops once it passes the capacity, so no write leaves the buffer. The ranks are looked up in the band only after they are checked against its count, and the selection within it works on the binding's own copy. A thread that writes the array meanwhile gets a meaningless median, as before.

**Memory.** The band's buffer, two bytes for each element of the array, of which about five sixty-fourths are touched on data nearly in order; then, when the band is not in order, the selection's 64 KB of counters and a buffer as long as the band's middle digit.

**How the parameters were chosen.** By timing, and by replaying the test and the band in NumPy on the shapes below at 32,768, 131,072 and 1,048,576 elements, five arrays each, to see which would be caught, which would hit and which would miss:

- *A margin of two sample elements rather than one.* With one, the band is three steps wide and the noisy million took 0.55 to 0.57 ms (1.70x to 1.81x) where it takes about 0.60 ms (1.5x to 1.56x). But a sample holding two elements moved far from their place shifts the sorted sample by two, past a margin of one: two of fifteen arrays in order but for 1% of their elements swapped missed, and a miss costs the band's read on top of the selection's three. With two, none of them missed, and of all 150 replays one did, on an array 5% of whose elements are random outliers.
- *At most 8 of 63 steps against the direction, rather than 4.* With 4, noise of `normal(0, 0.03)` failed the test at 131,072 elements and stayed 0.95x NumPy; with 8 it is caught and the replays did not miss more.
- *From 2,048 elements.* Below that NumPy's call is mostly its Python, and the selection was not behind on this shape (2.2x at 1,024). On data exactly in order the band, read at its places, was 6% quicker than the first read's test of order at 2,048 elements and 18% at a million, and no quicker at 1,024. A first try that ran the selection on the band even when it was in order was 7% slower than the test of order at 16,384 elements.
- *A quarter of the array for the band's buffer*, more than three times the five steps the band takes on such data.

**Measured.** From Python, Apple M1 Pro, NumPy 2.5.5; plain NumPy, the selection without the band and with it, alternating in one process, nine rounds, the minimum of each; load average 6.3 to 6.7. The figure is NumPy's time over the binding's, before and after:

| Data | 4,096 | 131,072 | 1,048,576 |
|---|---|---|---|
| normal | 1.95x, 1.93x | 7.84x, 7.86x | 5.99x, 6.39x |
| sky: `normal(100, 5)`, 2% stars | 1.72x, 1.71x | 5.60x, 5.59x | 7.58x, 7.59x |
| ten whole numbers | 1.49x, 1.48x | 5.30x, 5.31x | 4.83x, 4.77x |
| `sin(0.001 i)` | 1.19x, 1.21x | 1.26x, 1.26x | 1.24x, 1.24x |
| a random walk | 1.36x, 1.34x | 1.07x, 1.07x | 1.13x, 1.13x |
| `linspace(0, 10) + normal(0, 1)`, a drift | 0.85x, 0.85x | 2.78x, 2.78x | 1.67x, 1.66x |
| ascending | 3.94x, 4.34x | 1.77x, 2.10x | 1.71x, 2.03x |
| descending | 4.14x, 4.63x | 2.02x, 2.40x | 2.00x, 2.36x |
| ascending whole numbers 0 to 999 | 3.86x, 4.32x | 2.34x, 2.78x | 1.70x, 2.01x |
| ascending plus `normal(0, 0.001)` | 1.46x, 2.87x | 0.94x, 1.91x | 0.74x, 1.53x |
| ascending plus `normal(0, 0.01)` | 1.39x, 2.82x | **0.75x, 1.56x** | **0.77x, 1.56x** (0.93 ms; 1.21 ms to 0.60 ms) |
| ascending plus `normal(0, 0.02)` | 1.48x, 3.10x | 0.91x, 1.85x | 0.84x, 1.69x |
| ascending plus `normal(0, 0.03)` | 1.47x, 3.18x | 0.95x, 1.91x | 0.96x, 1.88x |
| ascending plus `normal(0, 0.05)` | 1.43x, 1.43x | 1.14x, 1.15x | 1.15x, 1.15x |
| ascending plus `normal(0, 0.1)` | 1.48x, 1.48x | 1.58x, 1.58x | 1.40x, 1.41x |
| ascending plus `normal(0, 0.3)` | 1.49x, 1.49x | 3.79x, 3.82x | 3.30x, 3.29x |
| descending plus `normal(0, 0.01)` | 1.61x, 3.01x | 1.16x, 2.31x | 1.18x, 2.31x |
| ascending, 1% of the elements swapped | 1.55x, 2.94x | 1.27x, 2.55x | 3.07x, 6.00x |
| ascending, 5% of the elements random | 1.77x, 3.46x | 5.49x, 10.2x | 1.35x, 2.79x |

The first six rows, and noise from `normal(0, 0.05)` on, fail the test and are the selection as before: the differences are within the noise of a busy machine, and the largest (normal at a million, 5.99x and 6.39x) was within 1.5% in runs of fifteen rounds. With that much noise the selection was already faster than NumPy, whose pivots are no longer good. The drift's 0.85x at 4,096 elements has nothing to do with order: its values span a few binades, which the selection counts more than once.

`bn.nanmedian` of an array without a NaN calls the same selection, and takes the band too: against bottleneck, on the noisy million 1.49x before and 3.04x after (1.81 ms; 1.22 ms to 0.60 ms), at 131,072 elements 1.22x and 2.51x, and at 4,096, where bottleneck was faster, 0.87x and 1.73x. `np.quantile` and `np.percentile` share the first read of the selection, not this test, and are unchanged: on this shape they were already faster than NumPy, whose partition at many ranks is slow on it ([quantile-design.md](quantile-design.md#data-nearly-in-order)).

## The sort and the selection on a pool

The sort of a short array is an insertion sort, which branches on every comparison, and its limit of 64 elements was measured on one array called over and over, where the branch predictor learns that array's comparisons ([pool-timing-design.md](pool-timing-design.md), [issue 464](https://github.com/sofeikov/hotkernels/issues/464)). The selection counts, and its branches do not depend on the values. Timed again from Python on a pool of 1,024 arrays, each call on the next, with the sort taken up to 128 elements in one build made for the measurement and the selection taken at every size in another (Apple M1 Pro, load average 20 to 60), the time of `np.median(x)` with hotkernels installed:

| Elements | 16 | 32 | 40 | 48 | 56 | 64 | 96 | 128 |
|---|---|---|---|---|---|---|---|---|
| Sort, a pool | 0.22 µs | 0.43 µs | 0.57 µs | 0.69 µs | 0.87 µs | 1.02 µs | 1.86 µs | 2.95 µs |
| Sort, one array | 0.11 µs | 0.18 µs | | 0.32 µs | | 0.46 µs | 1.21 µs | 2.32 µs |
| Selection, a pool | 0.74 µs | 0.78 µs | | 0.79 µs | | 0.84 µs | 0.91 µs | 0.99 µs |

On a pool the sort is the slower from about 56 elements, so `MEDIAN_F64_SORT_MAX_N` is 48: the sort serves 48 elements or fewer and the selection the rest. NumPy takes 6 µs to 7 µs at every size here, so either way the call is 6x to 28x faster than NumPy; the change gains 0.1 µs to 0.2 µs from 49 to 64 elements. The limit is the same on x86-64, where it was not measured: it chooses between two routines of the binding's own, and an insertion sort branches on any processor.

## x86-64

There is no x86-64 machine here. The selection is portable C: the vector loops use the compiler's vector types (four 64-bit lanes on x86-64, compiled for the kernels' AVX2 level, two on ARM64), and the rest is scalar. Correctness on x86-64 is checked by `delivery check` in CI. No x86-64 speed figure is claimed.

## Left for later

- **bottleneck's `nanmedian`** (15.9% of `astropy_timeseries`) and **`np.quantile` and `np.percentile`** (6.5% of `pandas_sales`): built since, on this selection extended to several ranks at once ([quantile-design.md](quantile-design.md)).
- **`np.median` along an axis**, and with `overwrite_input=True`.
