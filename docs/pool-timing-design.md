# Timing sorts and searches on a pool of arrays

This answers [issue 464](https://github.com/sofeikov/hotkernels/issues/464): `delivery time` timed every statement on one array, called over and over, and for a routine of NumPy's that branches on its data the processor learns that one array's branches. NumPy then looks much faster than it is on the data a program gives it, where each call sorts or searches another array. `delivery time` now times sorts, searches and selections on a pool of arrays, each call on the next, and every limit that was set against such a routine of NumPy's has been measured again that way. It was written with the code, in the same pull request, together with [issue 466](https://github.com/sofeikov/hotkernels/issues/466), the default kind of `np.argsort` on arrays nearly in order, whose answer is in [argsort-default-design.md](argsort-default-design.md#input-nearly-in-order).

Every figure is ARM64's, measured on an Apple M1 Pro with NumPy 2.5.5 while other work ran on the machine (load averages of 5 to 60), so the ratios are what to read. x86-64 was not measured: [Other platforms](#other-platforms).

## Summary

- **On one array NumPy's sorts look up to four times faster than they are.** `np.argsort(x)` of 256 float64 took NumPy 2.4 µs on one array called over and over and 8.9 µs on a pool of 1,024 arrays; at 1,024 elements 9.4 µs against 43 µs. A timsort, a binary search and the insertion sort of a selection's short arrays are biased the same way, by less.
- **`delivery time` times these statements on a pool.** The statements of `argsort`, `sort`, `lexsort`, `searchsorted`, `interp`, `median`, `quantile`, `percentile` and `unique` are timed on as many arrays of the same kind as fit in 64 MB, at most 1,024, each built from a seed of its own, one call on each in turn. Its report marks them.
- **Four limits move, on ARM64.** The stable `argsort`, the default kind, the stable `np.sort` and `np.lexsort` were left to NumPy below 256 elements; on a pool the kernel is level with NumPy at 96 and 1.12x to 1.28x faster at 128 for every kind of data, so they are taken from 128. The median of a short float64 array is found by an insertion sort up to 64 elements and by the selection above; on a pool the sort is the slower from about 56 elements, so it now stops at 48. x86-64 keeps its sort limits; the median's is shared and moves there too.
- **The default kind takes some arrays nearly in order, on ARM64.** Timed on a pool, NumPy's quicksort is 1.4x to 2.6x slower than the kernel from 4,096 elements on a sorted array whose few stray elements belong far from where they are, and quicker than it where they belong near. The binding now tells the two apart and takes the first from 4,096 elements ([issue 466](https://github.com/sofeikov/hotkernels/issues/466); [argsort-default-design.md](argsort-default-design.md#input-nearly-in-order)).
- **The rest stand.** The counts over a short sorted array, the limit of `np.interp`, the short-row sorts' share of rows left to NumPy and the selection's own sizes were set on data no predictor learns, or between two routines of the binding's own that do not branch on the data, or err on NumPy's side. [The limits](#the-limits) gives each with its figures.
- **The judge's NumPy column has the same bias, up to a few thousand elements.** The judge times on a pool of at most 64 inputs and 4,096 elements in all: 16 arrays at 256 elements, one from 4,096. On that pool NumPy's default argsort is 1.2x to 1.7x faster than on fresh arrays up to 4,096 elements, its binary search 1.1x to 1.3x and its partition up to 5x. That is left to [issue 473](https://github.com/sofeikov/hotkernels/issues/473): [The judge](#the-judge).

## The bias

`np.argsort(x)` of normally distributed float64, NumPy alone, the minimum of five batches going round a pool of arrays of the same kind, each another draw (load average 5):

| Elements | One array | 16 arrays | 256 arrays | 1,024 arrays | 4,096 arrays |
|---|---|---|---|---|---|
| 16 | 0.79 µs | 0.79 µs | 0.85 µs | 0.91 µs | 0.91 µs |
| 64 | 1.05 µs | 1.06 µs | 2.07 µs | 2.17 µs | 2.18 µs |
| 256 | 2.44 µs | 5.76 µs | 8.92 µs | 8.99 µs | 8.93 µs |
| 1,024 | 9.39 µs | 41.2 µs | 42.9 µs | 43.3 µs | 43.1 µs |

The processor's branch predictor keeps the outcome of each branch by the path that led to it, and the partitioning of one array, sorted again, takes the same path every time. A sort of a few dozen elements is learned whole; by 256 elements it takes many arrays to outgrow what the predictor holds, and a pool of 16 still leaves NumPy a third faster than on fresh data. Beyond about 1,024 arrays nothing more changes, so that is the pool's size.

The binding's own sorts are radix sorts and counts whose branches do not depend on the data, so they take the same time on one array and on a pool. A comparison of the two on one array therefore favours NumPy wherever NumPy branches on the data, and a limit set that way leaves calls to NumPy that the kernel would answer faster.

## How `delivery time` times on a pool

A statement whose operation is in `POOLED_OPERATIONS` (`delivery/timing.py`) is timed on a pool:

- **The arrays.** The statement's own builder makes them, once per array. It draws from `_rng(n)`, which seeds a generator with `(SEED, n)` for the first array, the one the statement was timed on before, and with `(SEED, n, k)` for the k-th other. A context variable set around each call of the builder carries `k`, so the builders are unchanged: an array of ten values stays ten values, a sorted array stays sorted, and a search's sorted array and its needles are both drawn again.
- **How many.** As many as fit in `POOL_BYTES`, 64 MB, counting every array among the arguments, and at most `POOL_MAX`, 1,024: 1,024 arrays up to 8,192 float64, 128 at 65,536 and 8 at a million. At a million elements one array is far more than the predictor holds, and a pool only keeps the data from being in a cache, as fresh data seldom is.
- **The calls.** A batch is a list of argument tuples made before it is timed, the pool repeated, and the timed loop calls the statement once on each. A statement timed on one array goes through the same loop with a pool of one, so the loop costs both kinds the same.
- **Routing.** Before the first batch with hotkernels installed, the statement is called once on every array of the pool and the counters checked: a pool of arrays of one kind must all be taken by the kernel, or all left to NumPy, or the timing would describe a mixture.
- **The report** marks the data of such a statement with `*` in the terminal, and gives the pool's size in the Markdown of a recorded run. `Measurement.pool` keeps it in the JSON; a file recorded before has no such field and reads as a pool of one.

The other statements are still timed on one array. Their routines (sums, elementwise loops, masks) branch on the length of an array, not on its values, and a pool would only take their data out of the cache.

## The limits

Each limit below was set by a comparison with NumPy, or between two routines, on one array. It was timed again on a pool, with the binding built for the measurement with the limit moved out of the way, both routines' times taken from Python, the minimum of nine alternating batches.

### `np.argsort`, `np.sort` and `np.lexsort` of one dimension

[sort-design.md](sort-design.md#the-limit-on-a-pool) has the tables. How many times faster the kernel is than NumPy, on a pool of 1,024 arrays (load average 5 to 25), with the same on one array for comparison:

| Call | Data | 64 | 96 | 128 | 160 | 192 | 256 |
|---|---|---|---|---|---|---|---|
| `np.argsort(x, kind='stable')` | float64 | 0.89x | 1.03x | 1.28x | 1.53x | 1.73x | 2.04x |
| | the same, one array | 0.74x | 0.77x | 0.99x | 0.96x | 1.21x | 1.46x |
| | int64, the whole range | 0.80x | 0.97x | 1.16x | 1.42x | 1.57x | 1.90x |
| | uint64, the whole range | 0.80x | 0.97x | 1.17x | 1.44x | 1.56x | 1.93x |
| `np.argsort(x)` | float64 | 0.87x | 0.96x | 1.16x | 1.32x | 1.47x | 1.68x |
| | the same, one array | 0.44x | 0.39x | 0.42x | 0.42x | 0.46x | 0.48x |
| | int64, the whole range | 0.84x | 0.98x | 1.17x | 1.35x | 1.53x | 1.79x |
| `np.sort(x, kind='stable')` | float64 | 1.32x | 1.37x | 1.73x | 1.86x | 2.18x | 2.70x |
| | int64, the whole range | 0.82x | 0.93x | 1.12x | 1.30x | 1.44x | 1.72x |
| `np.lexsort((x,))` | float64 | 0.79x | 0.95x | 1.22x | 1.47x | 1.67x | 2.03x |
| `np.lexsort((x, y))` | float64, then int64 of ten values | 1.03x | 1.23x | 1.56x | 1.94x | 2.19x | 2.65x |

Data of few values, and the identifiers a table is keyed by, are faster still (1.9x to 2.2x at 64 elements). On one array the stable kinds looked level at 128 to 160 elements, which is where the limits were set, a little above, at 256; the default kind looked slower than NumPy at every size below 384. **Verdict: `ARGSORT_MIN_N`, `ARGSORT_DEFAULT_MIN_N`, `HK_SORT_STABLE_MIN_N` and `LEXSORT_MIN_N` are 128 on ARM64**, where every kind of data measured is 1.12x to 1.28x faster, and the worst at 96 is 0.93x. They stay 256 on x86-64.

### The median of a short array

`np.median(x)` of float64 finds the middle elements by an insertion sort of a copy on the stack up to `MEDIAN_F64_SORT_MAX_N` elements, and by the selection above ([median-large-design.md](median-large-design.md#the-sort-and-the-selection-on-a-pool)). The insertion sort branches on every comparison; the selection counts. Time of the call with hotkernels installed (NumPy takes 6 µs to 7 µs at every size here):

| Elements | 16 | 32 | 40 | 48 | 56 | 64 | 96 | 128 |
|---|---|---|---|---|---|---|---|---|
| Sort, a pool | 0.22 µs | 0.43 µs | 0.57 µs | 0.69 µs | 0.87 µs | 1.02 µs | 1.86 µs | 2.95 µs |
| Sort, one array | 0.11 µs | 0.18 µs | | 0.32 µs | | 0.46 µs | 1.21 µs | 2.32 µs |
| Selection, a pool | 0.74 µs | 0.78 µs | | 0.79 µs | | 0.84 µs | 0.91 µs | 0.99 µs |

On one array the sort took 0.46 µs at 64 elements, which is where the limit was set. On a pool it takes 1.02 µs there, slower than the selection's 0.84. **Verdict: `MEDIAN_F64_SORT_MAX_N` is 48**, on both architectures: the sort and the selection are the binding's own on each, and the comparison is between them, not with NumPy.

### The count over a short sorted array

`np.searchsorted` over a sorted array of a few elements is answered by counting the elements below each needle, up to `SEARCH_EDGES_MAX_F64`, `_F32` and `_I64` elements (15, 10 and 12 on ARM64), and by the search kernels above ([search-edges-design.md](search-edges-design.md#where-it-stops)). The limits were set against the kernels with a million random needles, which no predictor learns, so the bias could only have come from fewer needles. Timed again from Python on a pool, the count in one build made for the measurement (taken up to 32 elements) and the kernels in another (taken at every length), how many times faster the count is than the kernel, each normalised by NumPy's time in its own run (load average 20 to 90):

| Elements | float64, 1,024 needles | float64, 65,536 | float32, 1,024 | float32, 65,536 | int64, 1,024 | int64, 65,536 |
|---|---|---|---|---|---|---|
| 8 | 1.63x | 2.18x | 1.10x | 1.27x | 1.11x | 1.25x |
| 10 | 1.54x | 1.75x | 1.06x | 1.11x | 1.10x | 1.20x |
| 12 | 1.43x | 1.48x | 0.92x | 0.93x | 0.98x | 1.02x |
| 14 | 1.19x | 0.98x | 0.87x | 0.78x | 0.86x | 0.87x |
| 15 | 1.19x | 1.12x | 0.84x | 0.72x | 0.82x | 0.83x |
| 16 | 0.96x | 0.96x | 0.83x | 0.71x | 0.70x | 0.67x |
| 20 | 0.94x | 0.97x | 0.78x | 0.71x | 0.68x | 0.65x |

With 16 needles both take 0.4 µs, the cost of the call. The kernels took the same time on a pool as on one array, within 4% at 1,024 needles: their needles are random either way. **Verdict: the limits stand,** 15 float64, 10 float32 and 12 int64 elements, where the count is still level or faster and the next length is slower.

### The others

- **`np.interp`'s limit of 64 sample points per query** (`INTERP_MAX_POINTS_PER_QUERY`) compares the binding's pass over the sample points with the 30 ns NumPy spends on a query at the least. On fresh data NumPy spends more, so the limit errs on NumPy's side and stands.
- **The short-row sorts** have no limit on size: they take a matrix of any number of rows. Their one limit, the share of rows they leave to NumPy before the whole call is NumPy's (`SORT_ROWS_LEFT_SHARE`), was set on 174,762 rows, more than a predictor learns, and stands. Their width, at most 16 columns (`SORT_ROWS_MAX_COLS`), is where NumPy's own order of equal elements changes, not a timing.
- **The selection's own sizes,** `MEDIAN_WAYS_MIN_N` (eight sets of counters or one), `MEDIAN_BAND_MIN_N` (the test for data nearly in order) and `MEDIAN_SORT_CANDIDATES` (at most 64 candidates left are sorted), choose between counting loops whose branches do not depend on the values, and the timings of the median and the quantiles on a pool, which the table above and `delivery time` now give, include them. They stand.
- **`np.unique` and `np.isin`** have no limit of size against NumPy.

## The judge

The judge times every contender, NumPy included, on a pool of inputs (`_pool_size` in `judge/bench.py`): as many as keep 4,096 elements in all, at most 64. That keeps a kernel's data in the first-level cache, which is what the judge is for, and it was chosen for the same reason as here, so that a kernel's branches are not learned. But from 4,096 elements the pool is one input, and below it the pool is small: 16 arrays at 256 elements, 4 at 1,024. For a NumPy routine that branches on its data the NumPy column is then biased as `delivery time` was. NumPy alone, float64, the judge's pool against a pool of fresh arrays sized as `delivery time`'s, the minimum of seven batches; fresh over judge, so above 1 the judge's pool flatters NumPy:

| Routine | 64 | 256 | 1,024 | 4,096 | 16,384 | 65,536 |
|---|---|---|---|---|---|---|
| Arrays in the judge's pool | 64 | 16 | 4 | 1 | 1 | 1 |
| `np.argsort(x)`, the default kind | 1.64x | 1.70x | 1.28x | 1.20x | 1.02x | 0.94x |
| `np.argsort(x, kind="stable")` | 1.06x | 1.10x | 1.11x | 1.09x | 1.01x | 1.01x |
| `np.searchsorted(a, v)`, as many needles as elements | 1.24x | 1.27x | 1.16x | 1.08x | 1.03x | 0.99x |
| `np.partition(x, n // 2)` | 1.51x | 2.39x | 3.38x | 4.97x (8.06 µs to 40.0 µs) | 1.14x | 1.00x |

From 16,384 elements one array is more than the predictor holds, and the two pools agree.

The judge's ratio against NumPy for `argsort_*` (a stable sort), `searchsorted_*` and `interp_f64` therefore understates the kernels at the sizes where NumPy's branches fit the predictor, by about 1.1x to 1.3x at 4,096 elements and below; a spec against a quicksort or a selection would be understated by up to 5x; its comparison with the naive C and with an earlier kernel, on the same pool, is fair to both. The judge is not changed here: its pool is part of its design ([judge-design.md](judge-design.md)), and the change belongs there. The recommendation, filed as [issue 473](https://github.com/sofeikov/hotkernels/issues/473): time the NumPy column of a spec that declares its NumPy routine branchy (sorts, searches, selections) on a pool of fresh inputs sized as here, separately from the pool that keeps the kernel's data in the cache, and say so in the report. [numpy-pool-design.md](numpy-pool-design.md) did that, with a pool of 8 MB rather than 64, since there only NumPy moves out of the cache, and found nineteen specs whose NumPy routine branches, among them `x[mask]`, `np.arctan2` and `np.isin` as well as the sorts and searches.

## Other platforms

x86-64 was not measured. Its limits stay as they were: the four sort limits are now set per architecture in the binding, 128 on ARM64 and 256 on x86-64, and `hotkernels/hooks.py` holds both. On x86-64 NumPy sorts 64-bit keys of the default kind with x86-simd-sort's vector networks, which do not branch on the data the way an introsort does, and measured there on a pool after this design was written that sort was faster than the kernel, so the default kind is NumPy's on x86-64 at every size and neither its limit nor the spread rule of [issue 466](https://github.com/sofeikov/hotkernels/issues/466) applies there ([argsort-default-design.md](argsort-default-design.md#other-platforms)). The median's sort limit is shared: it compares two routines of the binding's own, and the insertion sort branches on any processor. `delivery time` times on a pool there too.

## Documents that change

`docs/sort-design.md`, `docs/argsort-default-design.md`, `docs/median-large-design.md`, `docs/search-edges-design.md` (the verdicts), `docs/delivery-design.md` (the hook table and how `delivery time` times), `docsite/pages/start.md`, `hotkernels/README.md`, `README.md` (the recorded runs), `docsite/static/widgets/router.js`, and the header comments of the limits in the binding.
