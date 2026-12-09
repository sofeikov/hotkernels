# Timing NumPy's branchy routines on fresh inputs in the judge

This answers [issue 473](https://github.com/sofeikov/hotkernels/issues/473). The judge times every contender on one small pool of inputs, which keeps a kernel's data in the fastest cache. For a NumPy routine whose branches depend on the data, such as a sort, a binary search or a boolean index, the processor learns the branches of those few inputs, and NumPy then looks faster than it is on data it has not seen. [pool-timing-design.md](pool-timing-design.md#the-judge) found this while fixing the same fault in `delivery time`. Now a spec says when its NumPy routine branches on the data, and the judge times that spec's NumPy column on a pool of fresh inputs of its own. The kernel and the naive C keep the small pool. It was written with the code, in the same pull request.

Every figure is ARM64's, measured on an Apple M1 Pro with NumPy 2.5.5 while other work ran on the machine (load averages of 3 to 16 for the survey, 26 to 86 for the judge's runs before and after), so the ratios are what to read. x86-64 was not measured: [Other platforms](#other-platforms).

## Summary

- **The bias reaches more than sorts and searches.** Every spec's NumPy routine was timed on the judge's pool and on 1,024 fresh inputs. For nineteen the predictor's share, learned on the judge's pool, took more than 10% off NumPy's time at some size: the stable `argsort` by up to 1.3x, `x[mask]` and `x[mask] = value` by up to 2.5x, `np.searchsorted` on floats by up to 3.8x, and also `np.arctan2`, `np.isin`, `m.any(axis=1)`, `np.nonzero` of a matrix and `np.unique` with its inverse. [Which specs](#which-specs) has the table.
- **A spec declares it:** `Kernel(numpy_branches=True)`. The nineteen do.
- **NumPy's pool for such a spec** holds as many inputs as fit in 8 MB, at most 1,024 and never fewer than the kernel's pool, and begins with the kernel's pool. The kernel's own timing, the naive C's, `compare` and the table of the close placement do not change.
- **8 MB, not the 64 MB of `delivery time`.** The kernel stays in the fastest cache, and NumPy's data should not move further from the core than it must. On copies of the judge's pool, its branches at a larger pool's footprint, NumPy took 0.92 to 1.20 times its time on the pool itself up to 8 MB, either way and with no trend in the size; from 32 MB a binary search took 1.36 to 1.51 times as long at every size, for the cache alone. [The size of NumPy's pool](#the-size-of-numpys-pool).
- **The report says so,** under the table, and the JSON gives NumPy's pool at every size.
- **What it changes.** NumPy's times for the nineteen rise at 65,536 elements and below, where its branches fit the predictor, and the kernels' speedups over NumPy rise with them: `searchsorted_f64` with 64 needles from 5.97x to 27.2x at 4,096 elements, `compress_f64` from 23.1x to 39.4x. [Before and after](#before-and-after) has three kernels' runs. From a million elements nothing measurable moves, so the README's table of kernels, at 1,048,576 elements, stands. Results recorded before this change keep their figures; [Recorded results](#recorded-results) says how they are marked.

## The bias, spec by spec

Each spec's NumPy routine (`numpy` where the spec gives one, else its oracle) was called on its default timing data in three pools: the judge's own (as many inputs as keep 4,096 elements in all, at most 64), 1,024 fresh inputs, the judge's pool's first entries and then further seeds (fewer where 1,024 would pass 64 MB), and as many copies of the judge's pool as the fresh one has inputs. The copies take the branches of the judge's pool at the addresses and footprint of the fresh one, so fresh over copies is what the predictor gives NumPy, and copies over the judge's pool what the cache gives it. The minimum over five batches of 10 ms going round the pool.

### Which specs

Fresh over copies, the predictor's share, for the specs above 1.10 at some size; the judge's pool has 64, 16, 4, 1 and 1 inputs at these sizes (21, 5, 1, 1, 1 for `argsort`, whose scratch output is three times the input):

| Spec | NumPy call | 64 | 256 | 1,024 | 4,096 | 16,384 |
|---|---|---|---|---|---|---|
| `searchsorted_f32` | `np.searchsorted(a, v)`, 64 needles | 1.22x | 3.29x | 3.79x | 3.66x | 2.95x |
| `searchsorted_f64` | the same | 1.20x | 2.94x | 3.69x | 3.33x | 2.22x |
| `searchsorted_right_f32` | `side="right"` | 1.15x | 1.56x | 3.66x | 3.60x | 2.85x |
| `searchsorted_right_f64` | the same | 1.17x | 1.79x | 3.65x | 3.22x | 2.98x |
| `maskfill_f32` | `x[mask] = value`, half True | 1.29x | 1.90x | 2.30x | 2.47x | 1.72x |
| `maskfill_f64` | the same | 1.27x | 1.70x | 2.32x | 2.54x | 1.60x |
| `compress_u8` | `x[mask]`, half True | 1.35x | 1.77x | 2.01x | 1.94x | 1.21x |
| `compress_i16` | the same | 1.26x | 1.73x | 1.99x | 1.94x | 1.19x |
| `compress_f32` | the same | 1.32x | 1.68x | 1.74x | 1.82x | 1.20x |
| `compress_f64` | the same | 1.25x | 1.59x | 1.77x | 1.86x | 1.19x |
| `atan2_f64` | `np.arctan2(y, x)` | 1.33x | 1.48x | 1.49x | 1.43x | 1.04x |
| `unique_inverse_i64` | `np.unique(x, return_inverse=True)` | 1.07x | 1.17x | 1.33x | 1.42x | 1.14x |
| `isin_i64` | `np.isin(x, test)` | 1.01x | 1.14x | 1.29x | 1.38x | 1.14x |
| `isin_i32` | the same | 1.00x | 1.05x | 1.32x | 1.24x | 1.14x |
| `any_rows_bool` | `m.any(axis=1)`, rows of 22 | 0.99x | 1.04x | 1.11x | 1.37x | 1.15x |
| `argsort_f64` | `np.argsort(x, kind="stable")` | 1.09x | 1.30x | 1.33x | 1.08x | 1.02x |
| `argsort_i64` | the same | 1.22x | 1.28x | 1.21x | 1.07x | 1.05x |
| `argsort_u64` | the same | 1.22x | 1.27x | 1.22x | 1.07x | 1.02x |
| `nonzero_2d_bool` | `np.nonzero(m)` | 1.04x | 1.05x | 1.14x | 1.09x | 1.05x |

Copies over the judge's pool, the cache's share, was 0.91x to 1.14x for all of them but the four searches, where it rose to 1.4x to 2.3x on the 33 MB to 64 MB pools at 4,096 and 16,384 elements: the reason NumPy's pool is smaller than this survey's ([The size of NumPy's pool](#the-size-of-numpys-pool)). The searches are biased the most because a call of 64 needles is only 64 short paths through the array, the same paths on every call of one input. From 65,536 elements most of the bias is gone, but not all: `isin_i64` read 1.65x on 16 fresh inputs at 65,536 elements and 1.52x on 4 at 262,144, `maskfill_f32` 1.10x at 65,536, and nothing at a million elements for any of them (0.98x to 1.00x for `isin_i64`, `compress_u8`, `maskfill_f32`, `any_rows_bool` and `atan2_f64`).

### Which are not

- **`interp_f64`**, which the issue named. Its predictor's share was 1.03x to 1.11x, and the cache's share larger: on the copies of its 64 queries' tables NumPy took 1.25x longer at 4,096 sample points on 16 copies (1 MB) and 2.07x on 256, so any pool larger than the judge's would time mostly the cache. Its timed sets agree: 1.00x to 1.08x for the predictor with 1,000 queries, and none with ordered queries. It is left on the kernel's pool.
- **`searchsorted_i64` and `searchsorted_right_i64`.** NumPy's search over int64 took the same time on fresh inputs as on copies, 0.93x to 1.01x with 64 needles and 0.98x to 1.07x with 1,000; what rose with a larger pool was the cache's share alone. Whatever NumPy's int64 search does, the predictor gives it nothing measurable, where it gives its float searches up to 3.8x.
- **`unique_i64` and `unique_counts_i64`**: 0.99x to 1.02x, though `np.unique` sorts. Its sort of int64 labels gains nothing from the predictor on these data, where the quicksort behind `return_inverse` gains up to 1.42x.
- **The other 48**, the reductions, running sums and maxima, `np.where`, `np.histogram`, `np.bincount`, `np.nonzero` of one dimension and the casts: within 1.05x at every size but three single readings, `count_nonzero_f64` 1.10x and `sum_f64` 1.08x at 4,096 and `minimum_reduce_f64` 1.12x at 16,384. Taken again, fresh and copies agreed for all three (1.09x and 1.08x, 1.13x and 1.10x, 1.32x and 1.35x at 4,096 on 256 inputs): what moves them is the cache, since these routines stream their data, and not the predictor.

## How the judge times it

- **The spec says it.** `numpy_branches: bool = False` on `Kernel`. A person who writes a spec knows whether NumPy's routine sorts, searches or selects, and can be asked in review; the table above is how to find out.
- **NumPy's pool** (`numpy_pool_size` in `judge/bench.py`) has as many inputs as fit in `FRESH_POOL_BYTES`, 8 MB, counting every input array of a call, at most `FRESH_POOL_MAX`, 1,024, and never fewer than the kernel's pool. For float64 of one input that is 1,024 inputs up to 1,024 elements, 256 at 4,096, 16 at 65,536, 4 at 262,144 and one, the kernel's own, from 1,048,576.
- **Its first inputs are the kernel's pool**, the same arrays, and the rest are built by the same function from the next seeds: random data, a timed class or a distribution, prepared as the spec says (`np.sort` for a search's array). Only the seed differs.
- **NumPy goes round its pool** as the kernel goes round its own: one call on each in turn, the repeat count calibrated as before. Nothing else about the samples, their interleaving or the statistics changes.
- **The kernel and the naive C keep the small pool.** Their comparison is fair as it was, since both see the same inputs and neither is NumPy. `compare`, which times no NumPy, and the table of the close placement, which leaves NumPy out, are unchanged.
- **The report says so.** Under the main table of such a spec: "NumPy's routine branches on the data, so its column is timed on fresh inputs, up to 1,024 of them or 8 MB, where the other columns go round a few that fit the fastest cache. On those few the processor would learn NumPy's branches." The JSON report has `numpy_pool`, NumPy's pool by table and size.
- **The selftest** times the `compress_f32` fixture with and without the flag, and requires the kernel's pool to be the same arrays either way, NumPy's to be `numpy_pool_size` distinct inputs beginning with the kernel's, and a spec without the flag to give NumPy the kernel's pool.

## The size of NumPy's pool

`delivery time` times both sides on a pool of up to 64 MB or 1,024 arrays ([pool-timing-design.md](pool-timing-design.md#how-delivery-time-times-on-a-pool)), and the issue proposed the same here. That pool is fair there because the binding and NumPy go round the same arrays. Here the kernel stays in the fastest cache, so every byte NumPy's pool adds beyond it can cost NumPy time the kernel does not pay. NumPy alone, fresh over the judge's pool, and in brackets copies over the judge's pool, at pools of 16 to 1,024 inputs (the size in MB is the pool's):

| Spec, elements | 16 | 64 | 256 | 1,024 |
|---|---|---|---|---|
| `searchsorted_f64`, 4,096 | 1.98x (0.98) | 3.58x (0.98) | 4.12x (1.00), 8 MB | 4.57x (1.41), 33 MB |
| `searchsorted_f64`, 16,384 | 2.48x (1.01) | 3.83x (1.02), 8 MB | 5.12x (1.51), 33 MB | |
| `searchsorted_f64`, 65,536 | 3.54x (0.98), 8 MB | 4.76x (1.36), 33 MB | | |
| `maskfill_f64`, 4,096 | 2.23x (0.97) | 2.40x (1.18) | 2.49x (1.00), 9 MB | 2.50x (1.00) |
| `compress_f64`, 4,096 | 1.69x (0.97) | 1.75x (1.09) | 1.76x (0.94), 9 MB | 1.77x (1.06) |
| `argsort_f64`, 1,024 | 1.34x (1.01) | 1.34x (1.00) | 1.35x (1.03) | 1.33x (1.00), 8 MB |
| `isin_i64`, 4,096 | 1.20x (0.98) | 1.26x (0.95) | 1.29x (0.94), 8 MB | 1.27x (0.95) |
| `interp_f64`, 4,096 | 1.36x (1.25) | 1.35x (1.32) | 1.73x (2.07), 16 MB | |

The M1 Pro's performance cores share 12 MB of second-level cache. Up to 8 MB the copies read 0.92x to 1.20x, either way and with no trend in the size (one reading of 1.68x, at 640 kB, was not repeated beside it), and from 32 MB they cost a binary search 1.36x to 1.51x at every size, which is not the predictor at all. 8 MB keeps all but the last few per cent of the predictor's share, except in one case: a search of few needles into a large array, below.

**What 8 MB leaves.** A pool sized by bytes holds fewer inputs as they grow, and the predictor learns the paths of a call, not its bytes. With 15 needles (`k15`, a timed set of the float searches) 256 inputs are needed before NumPy stops being learned: fresh over the judge's pool, 2.18x at 4,096 elements on 8 MB, but 1.06x at 65,536 on 16 inputs (8 MB), where 64 inputs (32 MB) read 2.17x with 1.18x of it the cache's. The NumPy column of those few-needle tables from 65,536 elements up is therefore still flattered. Raising the bytes would trade that for the cache's share, which flatters the kernel instead.

## Before and after

`uv run judge run <kernel> --unlocked`, once with the spec as it is here and once with `numpy_branches` taken out, one after the other, on a machine at load averages of 26 to 86 (CI and other sessions were running); the judge flagged one of the six runs as noisy. Only NumPy's column is the subject: the kernel's and the naive C's times are unchanged within that noise. NumPy's median time per call, before and after, and the kernel's speedup over NumPy:

`searchsorted_f64`, 64 needles, the default table:

| Elements | NumPy's pool | NumPy before | NumPy after | | vs NumPy before | vs NumPy after |
|---|---|---|---|---|---|---|
| 16 | 1,024 | 1.46 µs | 2.05 µs | 1.41x | 16.1x | 22.7x |
| 256 | 1,024 | 1.29 µs | 3.73 µs | 2.89x | 9.85x | 28.4x |
| 1,024 | 963 | 1.22 µs | 4.61 µs | 3.78x | 7.05x | 26.8x |
| 4,096 | 252 | 1.29 µs | 5.88 µs | 4.56x | 5.97x | 27.2x |
| 16,384 | 63 | 1.49 µs | 6.39 µs | 4.30x | 5.52x | 22.3x |
| 65,536 | 15 | 1.62 µs | 5.24 µs | 3.23x | 2.57x | 10.7x |
| 262,144 | 3 | 1.91 µs | 1.75 µs | 0.92x | 1.69x | 2.67x |
| 1,048,576 | 1 | 2.14 µs | 2.07 µs | 0.97x | 1.41x | 1.88x |
| overall | | | | | 4.57x | 9.43x |

Before, NumPy took about the same time at every size, 1.2 to 2.1 µs: it was answering 64 searches it had learned. After, its time grows with the depth of the search, as a binary search's should, up to 65,536 elements; from 262,144 elements NumPy's pool is 3 inputs and then one, and nothing changes. With 15 needles NumPy's time rose 1.37x to 2.41x up to 4,096 elements and 1.64x at 16,384, and nothing from 65,536 (1.05x), the limit [above](#the-size-of-numpys-pool) describes; with 1,000 needles 1.15x to 1.76x up to 65,536. Overall against NumPy, the three tables went from 4.57x, 6.18x and 10.1x to 9.43x, 8.69x and 11.7x.

`compress_f64`, `x[mask]` with half and with 5% of the mask True:

| Elements | NumPy's pool | half True, NumPy before → after | | 5% True, NumPy before → after | |
|---|---|---|---|---|---|
| 64 | 1,024 | 0.48 → 0.61 µs | 1.27x | 0.34 → 0.36 µs | 1.05x |
| 256 | 1,024 | 1.01 → 1.53 µs | 1.52x | 0.41 → 0.56 µs | 1.39x |
| 1,024 | 910 | 3.17 → 5.30 µs | 1.67x | 0.78 → 1.39 µs | 1.79x |
| 4,096 | 227 | 11.9 → 19.9 µs | 1.67x | 2.21 → 4.62 µs | 2.09x |
| 16,384 | 56 | 70.7 → 80.1 µs | 1.13x | 9.04 → 16.4 µs | 1.82x |
| 65,536 | 14 | 312 → 314 µs | 1.01x | 56.0 → 63.1 µs | 1.13x |
| 1,048,576 | 1 | 5.20 → 5.09 ms | 0.98x | 0.98 → 1.00 ms | 1.02x |

Against NumPy overall, 26.7x to 32.8x with half True and 15.7x to 19.7x with 5%. At 4,096 elements the kernel was 23.1x faster than NumPy before and is 39.4x now.

`argsort_f64`, `np.argsort(x, kind="stable")`, against the C it ships as (it has no assembly), on uniform data, scores and normal data:

| Elements | NumPy's pool | uniform, NumPy before → after | | scores | normal |
|---|---|---|---|---|---|
| 64 | 1,024 | 1.86 → 2.10 µs | 1.13x | 1.09x | 1.02x |
| 256 | 1,024 | 7.13 → 9.61 µs | 1.35x | 1.30x | 1.29x |
| 1,024 | 1,024 | 36.1 → 48.7 µs | 1.35x | 1.34x | 1.23x |
| 4,096 | 256 | 229 → 247 µs | 1.08x | 1.04x | 1.01x |
| 16,384 | 64 | 1.19 → 1.22 ms | 1.02x | 1.03x | 0.98x |

Against NumPy overall, 9.00x to 9.61x, 9.17x to 9.88x and 7.35x to 7.75x; at 1,024 elements 4.71x to 6.31x on uniform data. From 65,536 elements single readings moved by up to 0.57x on normal data, and the C's own time moved with them (80.8 to 47.3 ms at 4,194,304), which is the load of the machine, not the pool: NumPy's pool there is 16 inputs and fewer, on which the survey found nothing.

## Recorded results

The reports under `results/`, the README's table of kernels and the tables of [kernel-findings.md](kernel-findings.md) were taken before this change. They are not taken again here: as with the change to [short samples](judge-design.md#short-samples), a recording is a deliberate step taken when a kernel is run again, and a judge change marks what it makes stale rather than re-recording it.

- **The README's table** compares at 1,048,576 elements, where NumPy's pool is the kernel's own for every one of the nineteen but four (`compress_u8` 4 inputs, `compress_i16` 2, `any_rows_bool` and `nonzero_2d_bool` 8), and those four read 1.00x to 1.01x on 2 and on 8 fresh inputs at that size, with the cache's share 0.99x to 1.01x. It stands.
- **The geometric means against NumPy** in kernel-findings.md, over the eleven sizes from 16, include the small sizes, so for the nineteen they are lower than the judge now gives: the kernels look less far ahead of NumPy there than they are. That document's [How the numbers were taken](kernel-findings.md#how-the-numbers-were-taken) says so, and names them.

## Other platforms

x86-64 was not measured. The flag is on the spec, which both architectures share, so the nineteen are timed this way on x86-64 too. That cannot flatter NumPy: on a processor that does not learn a routine's branches, fresh inputs cost it at most the cache's share, which on the M1 Pro at 8 MB was within the noise of the machine. NumPy's routines differ there in places (x86-simd-sort for the default kind of sort, and other vector loops), so a spec this survey left out on ARM64 may branch on x86-64, and the survey of [The bias, spec by spec](#the-bias-spec-by-spec), run on that machine, is how to find out.

## Related work

[pool-timing-design.md](pool-timing-design.md) is the same fault in `delivery time`, with the table of how the bias falls as the pool grows, and [judge-design.md](judge-design.md#method) has the judge's pool. That measuring on a small fixed set of inputs biases a comparison is a case of the measurement bias Mytkowicz et al. found in systems research, where a setup that looks innocuous favours one side consistently [[1]](#ref-1). The predictor's capacity for a history of outcomes, which is why a few dozen calls of a short sort or search are learned and a million random mask bits are not, is described for the TAGE family of predictors, the kind modern processors use, by Seznec [[2]](#ref-2).

## Documents that change

`docs/judge-design.md` (the spec format and the method), `docs/pool-timing-design.md` (the judge's part is answered here), `kernels/README.md` (the spec format), `docs/kernel-findings.md` (how the numbers were taken), `docsite/pages/report/judge.md` (the pool), and the nineteen specs.

## References

<a id="ref-1"></a>1. Todd Mytkowicz, Amer Diwan, Matthias Hauswirth and Peter F. Sweeney. 2009. Producing wrong data without doing anything obviously wrong! In *Proceedings of the 14th International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS '09)*, pages 265–276. <https://doi.org/10.1145/1508244.1508275>

How an experimental setup that seems not to matter can bias a measured comparison consistently. Read it for the general case of which this pool is one instance.

<a id="ref-2"></a>2. André Seznec. 2011. A new case for the TAGE branch predictor. In *Proceedings of the 44th Annual IEEE/ACM International Symposium on Microarchitecture (MICRO-44)*, pages 117–127. <https://doi.org/10.1145/2155620.2155635>

How a predictor of this family keys outcomes by the path of branches that led to them, over histories of geometric lengths. Read it to see why repeated inputs are learned whole.
