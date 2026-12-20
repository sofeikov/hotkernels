[% macro cell(c) %][% if c %][[ c.text ]][% if not c.significant %] <small>n.s.</small>[% endif %][% endif %][% endmacro %]
<p class="lede">This chapter has two halves. The first is every number the project has, with where it came from. The second is the list of ways those numbers are narrower than they look. A speedup table without the second half is an advertisement.</p>

## What a user gets: timings from Python

These are the figures that matter to someone running NumPy code: one Python statement, timed from call to result, on plain NumPy and again after `hotkernels.install()`. They include everything: NumPy's call path, the hook, the checks, any buffer the binding allocates.

<figure class="widget">
<div data-widget="pytimes"></div>
<figcaption>Recorded timings of Python statements at three sizes, on plain NumPy and with hotkernels installed. Switch to "Calls left to NumPy" to see what a hook costs a call it does not serve. Read from the recorded result in the repository when this site was built.</figcaption>
</figure>

| Statement | Elements | 16 elements | 1,048,576 elements |
|---|---|---|---|
| `np.argmax(x)` | float32 | 17.3x | 8.96x |
| `x.argmax()` | float32 | 4.02x | 8.97x |
| `np.clip(x, -0.5, 0.5)` | float32 | 10.7x | 7.62x |
| `np.clip(x, -0.5, 0.5)` | float64 | 9.27x | 3.93x |
| `x[mask]`, half selected | float32 | 2.33x | 38.2x |
| `x[mask]`, half selected | float64 | 2.38x | 21.6x |
| `x[mask] = 0.0`, half selected | float64 | 6.75x | 22.1x |
| `np.nonzero(mask)`, few selected | bool | 1.25x | 16.2x |
| `np.nonzero(m)`, rows of 22, few True | bool | 1.34x | 29.6x |
| `np.cumsum(x)` | int64 | 2.09x | 12.2x |
| `x.astype(np.float32)` | uint8 | 1.75x | 4.91x |
| `np.sum(x)` | uint8 | 41.9x | 13.2x |
| `np.count_nonzero(x)` | float64 | 4.04x | 2.72x |
| `np.histogram(x, 50, (-3.0, 3.0))` | float64 | 7.02x | 9.42x |
| `np.bincount(x)` | uint8 | 2.20x | 6.70x |
| `np.isin(x, eight_values)` | int64 | 64.9x | 19.0x |
| `np.searchsorted(a, v)` | float64 | 2.20x | 7.49x |
| `np.searchsorted(a, v, side='right')` | float64 | 2.17x | 7.79x |
| `np.digitize(x, bins)`, 1,000 bin edges | float64 | 1.77x | 26.5x |
| `np.interp(x, xp, fp)` | float64 | 6.05x | 29.4x |
| `np.cumsum(mask)`, half True | bool | 3.09x | 17.7x |
| `np.maximum.accumulate(x)` | int64 | 2.42x | 14.1x |
| `np.fmax.accumulate(x)` | float64 | 2.25x | 12.7x |
| `np.fmax.reduceat(x, starts)`, runs of 16, 5% NaN | float64 | 2.92x | 3.44x |
| `m.any(axis=1)`, rows of 22 | bool | 5.49x | 38.0x |
| `np.bincount(x)`, codes 0 to 63 | int16 | 3.96x | 9.33x |
| `np.bincount(x)`, codes 0 to 63 | int64 | 2.35x | 4.19x |
| `np.where(c, a, b)`, half true | float64 | 4.40x | 1.53x |

The search and `np.interp` rows are timed with as many needles as elements, and `np.digitize` with 1,000 bin edges. The run started at a load average of 2.7, on a machine that also runs other work.

Read the two columns as two different stories. At a million elements the number is the kernel. At 16 elements it is mostly NumPy's own call path being skipped: `np.sum` on 16 bytes is 42x faster because a 1.25 µs wrapper was replaced by a 30 ns call, not because of how the bytes are added, and `np.clip` is 11x faster because the kernel is called before NumPy's wrapper and ufunc machinery run.

**A whole program.** `examples/workload.py` in the repository is an ordinary NumPy script, written with no knowledge of hotkernels: it cleans a signal, summarises an 8-bit image and looks up some ids, using eleven of these operations on two million elements. It runs in **45 ms on plain NumPy and 8.4 ms with the one line added**, and every result is identical bit for bit.

**Whole programs.** [docs/benchmarks.md](https://github.com/sofeikov/hotkernels/blob/main/docs/benchmarks.md) times nineteen programs on an Apple M1 Pro and an Apple M4 Max, some written in the repository and the others libraries called as a user calls them or published benchmarks, on plain NumPy and with `install()`: they gain from 1.00x to 6.00x, by how much of their time is in calls a kernel takes. Where the rest of their time goes, program by program, is in [docs/applications-findings.md](https://github.com/sofeikov/hotkernels/blob/main/docs/applications-findings.md) and [docs/applications-second-findings.md](https://github.com/sofeikov/hotkernels/blob/main/docs/applications-second-findings.md). With the lazy layer's fusion on top, in the prototype, twenty-six programs at their large size on the M1 Pro run 0.98x to 5.14x of plain NumPy fused with `install()` in effect, where `install()` alone gives 0.97x to 5.28x: fusion's own gain is on expressions on large arrays, the cavity flow 2.80x where `install()` alone gives 1.00x. Every program, both ways and on both architectures, is in [what fusion gained]([[ root ]]report/fusion-results/).

**The cost of being there.** A call that reaches a hook and is not served costs 0.3 to 1.5 ns more than on plain NumPy: `x[3]` takes 52.6 ns on plain NumPy and 53.0 ns with hotkernels. Hooks that read keyword arguments cost a little more, or less where they skip NumPy's wrapper early: `np.clip(x, -0.5, None)`, which no kernel serves, goes from 1.12 µs to 844 ns at 16 elements and from 389 µs to 390 µs at a million.

## What the kernels do: timings as native functions

These are the judge's figures: each kernel called from C, against the naive C reference compiled with `clang -O3`, and against the NumPy statement called from Python. "All sizes" is the geometric mean over eleven sizes from 16 to 16,777,216 elements with its 95% interval; the four columns after it are single sizes. A row whose input is marked † is the mean of ten runs, and its brackets hold the lowest and highest of the ten instead.

| Kernel | Input | vs naive C, all sizes | at 16 | at 4,096 | at 1M | at 16M | vs NumPy at 1M |
|---|---|---|---|---|---|---|---|
[% for r in data.findings %]
| `[[ r.kernel ]]` | [[ r.input ]] | [% if r.c_kernel %]ships as its C[% else %][[ cell(r.vs_c) ]][% if r.vs_c and r.vs_c.interval %] <small>[[ r.vs_c.interval ]]</small>[% endif %][% endif %] | [[ cell(r.vs_c_at[0]) ]] | [[ cell(r.vs_c_at[1]) ]] | [[ cell(r.vs_c_at[2]) ]] | [[ cell(r.vs_c_at[3]) ]] | [[ cell(r.vs_numpy_1m) ]] |
[% endfor %]

"n.s." marks a difference the judge did not find statistically significant. Kernels timed on two kinds of input have a row for each and one for both together.

Three patterns are worth reading out of that table:

- **Speedups over the compiler peak in the middle.** At 16 elements fixed work dominates; at 16 million, memory does. The largest ratios are at 4,096 elements, where the data fits the first-level cache and the loop is all that is being measured.
- **The NumPy column and the C column measure different things.** `argmax_f32` is 26.6x over naive C and 8.82x over NumPy: NumPy's `argmax` was already better than naive C. `isin_i64` on wide values ties the C and is still 1.83x over NumPy. `clip` gains little over the compiler and a lot over NumPy. The C column is what assembly added. The NumPy column is what the user gains.
- **The two search kernels gain at the largest sizes**, where everything else fades, because overlapping cache misses is what they do.

### How these were measured

- **Machine.** Apple M1 Pro, macOS, NumPy 2.5.5, Apple clang 21. Native, one core.
- **Method.** 30 interleaved samples per contender per size; ratio of medians; paired bootstrap interval, as in [chapter 3]([[ root ]]report/judge/#deciding-what-faster-means).
- **Passes.** Most rows come from one pass on an idle machine. The rows of the eight second-shortlist kernels, the last in the table, are one recorded run each, taken on a quiet machine at a load average of 1.4 to 2.9: locked for six, and `--unlocked` for `fmax_reduce_f64` and `cumfmax_f64`, whose narrowed specs were not yet on the main branch when they were taken. The `clip` and search rows, marked †, were taken later on a machine that could not be made quiet (load average about 3 for most runs), so each is the mean of ten locked runs. Up to about 65,536 elements those runs agree within 1%; from a million elements up single runs differ by 10 to 15%.
- **Unlocked.** The judge normally refuses to time a kernel whose spec differs from the main branch. The single-pass runs were made in the same change that introduced the specs, with that refusal overridden, and the judge marks such results as untrusted. Nothing was recorded as an official result from those runs for that reason.

## Where a result is narrower than its number

### `np.isin`: it depends on the test values

The 75.6x over NumPy applies when all eight test values lie within 65,534 of each other (initially centred on the first test value, later changed to subtract the smallest test value so the order does not matter). For arbitrary 64-bit values the kernel is the compiled C: 1.83x over NumPy. At 16 elements the kernel is slower than naive C on wide values (0.87x), because it has tried and rejected the fast set-ups first.

### `np.clip`: it depends on the bounds, and with a zero bound on the data

- With neither `lo = +0.0` nor `hi = -0.0`, the two-operation path runs: about 1.6x over the compiled C in cache.
- With `lo = +0.0`, as in `np.clip(x, 0, 1)`, a three-operation path runs: about 1.3x in cache, *if the data holds no negative zeros*. One negative zero among the first 7,264 float32 elements (3,632 for float64) sends the rest of the array to the compare-and-select loop, however long the array is. Rounded data is such data.
- With `hi = -0.0` the kernel is the compare-and-select loop: the speed of the C.
- For reversed or NaN bounds the kernel is not used at all.

Against NumPy it is 3.5x to 11x faster in all of the cases it handles. The conditions affect how much of that is owed to assembly.

### Float `np.cumsum`: faster because it is a different sum

Not bit-identical, by necessity ([chapter 6]([[ root ]]report/arithmetic/#floats-exact-and-fast-are-mutually-exclusive)), and not monotonic on non-negative input. Installed only with `install(inexact=True)`. Running sums above about $10^{153}$ in float64 take the slow path. Arrays shorter than 32 float64 or 20 float32 elements are summed in NumPy's order and are exact.

### The mask kernels: weakest between the densities that are timed

Timed at 5% and 50% selected. Near 10% the switch between the sparse and dense plans mispredicts, and `nonzero_bool` measured about 2.8 times its 5% cost per element there. From Python, `x[mask]` on float64 keeps the kernel's speed, and on float32 nine tenths of it with half the elements selected and about five sixths with few, the rest being the scan that checks and counts the mask; `np.nonzero` keeps about nine tenths with half selected and three quarters with few, since on ARM64 a kernel that is told where its piece of the mask starts spared it a second pass over its indices ([chapter 7]([[ root ]]report/delivery/#scratch-output-and-the-cost-of-allocation)).

### `x[mask] = v`: writes elements it does not change

Identical results, but on ARM64 unselected elements in dense regions are stored back with their own bits. The array must be writable throughout. The binding holds the interpreter lock during the kernel so that no other Python thread can write in between. The x86-64 kernel writes only the selected elements, with masked stores, and runs without the lock above 8,192 elements.

### Scalar arguments: verified for the values listed, and no others

`clip` is checked with twelve pairs of bounds; `histogram` with sixteen bin counts and ranges; masked assignment with six values. Beside them every run draws four more combinations at random, from the ordinary to the extremes of each scalar's type. The judge has value classes for arrays and none for scalars, so a combination nobody listed is tried only when a run draws it, or one near enough.

## What the judge does not see

The judge is the reason any of this can be trusted, so its blind spots are the most important caveats in the report. Each of these was found the hard way.

| Blind spot | What it hid, or could hide |
|---|---|
| **Scalar combinations nobody listed** | The `clip` reference disagreeing with NumPy for reversed bounds; `clip`'s dependence on its bounds; the `histogram` overflow bug at the top of the float64 range, which no listed range was near. Every run now draws four combinations inside each kernel's domain, so a combination like that is found over runs, though not on each; one outside the domain the spec's draw knows of, such as reversed bounds, is still not tried |
| **A kernel's own thresholds** | The judge places data on a histogram's bin edges and next to them, but not at the distance from an edge where the `histogram` kernel's fast path starts checking; that evidence comes from separate differential tests |
| **One input per size from 4,096 elements up** | A branch predictor memorises a repeated input, so branchy code looks faster than it is up to about 16,384 elements. This understates the masked-assignment kernel at those sizes, and hides the mask kernels' own mispredictions |
| **Densities and distributions between the ones timed** | The mask kernels near 10% density; `bincount` on all-equal bytes, which runs at 2.1 ns per byte below 8,192 elements |
| **Few kinds of data at each large size** | Above 65,536 elements each length takes random data and one other kind in turn, so every kind meets the long arrays at one or two lengths in each scalar set, not at all of them: a path wrong on one kind of data at one length only would pass. `interp`'s large-array paths above its cap of 65,537 sample points are checked the same way |
| **A tolerance that widens with size** | For float32 `cumsum` from about 16,384 elements, the bound on random data is wide enough that a single skipped element would pass. Whole numbers whose sums are exact are compared bit for bit at every size, so a wrong sum is caught there; the rounding of a right one is held to the bound only |
| **Concurrent writers** | Another thread mutating an input while a kernel runs (with the interpreter lock released) cannot be generated by single-threaded judge inputs; bounded passes and lock rules handle it in the kernels and binding. Mask bytes above 1, signalling NaNs and in-place aliasing used to sit in this blind spot and are now generated and checked by the judge ([decline-design.md](https://github.com/sofeikov/hotkernels/blob/main/docs/decline-design.md)) |
| **Prefetch addresses** | Two kernels issue prefetch hints up to 256 KB past the end of very large arrays. A prefetch never faults and reads nothing, so this is safe, and invisible |

The pattern is consistent: the judge verifies what its generated inputs exercise. Every defect that got past it was in a region the generator did not reach, and each one that was found led to a new value class, a new scalar set or a new check in the binding.

## What is not delivered

- **`np.digitize` with decreasing bins.** It searches the bins reversed, as a view no kernel takes.
- **`np.interp` with `left`, `right` or `period`**, and with more than 64 sample points per query, where reading the sample points for NaN would cost more than the kernel saves.
- **One or two element types per operation.** `np.argmax` on int32, `x[mask]` on float16, `np.sum` on int64: all go to NumPy. (NumPy is already fast on several of those.)
- **One call at a time.** Every single-call kernel installed by `hotkernels.install()` serves one NumPy call, so `a * b + c` is still two passes over memory on its own. To compute a whole expression in one pass, `hotkernels` also ships [a lazy layer]([[ root ]]report/lazy/) (`hotkernels.get_lazy()`), [expression fusion]([[ root ]]report/fusion/) (`hotkernels.fuse.enable()` with 125 fused kernels across `float64` and `float32`), and opt-in PEP 523 replay (`hotkernels.install(replay=True)`); [its results]([[ root ]]report/fusion-results/) report what fusion gained on twenty-six programs and ten from other codebases, on both architectures.
- **Plain arrays only.** Subclasses reaching the function, method and indexing hooks go to NumPy.
- **`np.compress` with `axis` or `out`.** The compress kernels write past the elements they keep, so they never run on a buffer the caller owns.
- **Wheels for CPython 3.11 to 3.14.** With another Python, installing compiles the package.
- **Two platforms.** macOS on Apple Silicon, and Linux on x86-64 processors of the x86-64-v3 level. Anywhere else `install()` does nothing.
- **Free-threaded Python** is not supported.
- **NumPy before 2.3** is not supported. Earlier NumPy 2 releases answer `np.clip` and `np.count_nonzero` slightly differently, and the kernels give the later answer.

## Decisions that are still open

Three choices were made provisionally, each with a recommendation the implementation follows:

| Question | Why it is a question | Current answer |
|---|---|---|
| May masked assignment rewrite unselected elements? | It is the whole of the gain on dense masks, and it is observable by a concurrent writer | Yes on ARM64, with the interpreter lock held. On x86-64 it no longer arises: the kernel never writes them |
| May `clip` read and write the floating-point status register? | Without it the kernel is the compare-and-select loop, which ties the compiler in cache. It is more than "a pure function over its buffers" suggests | Yes, as a stated exception; flags are only ever added |
| Should float `cumsum` test for overflow once per block instead of four times? | About 12% faster from 256 to 16,384 elements. The proof that infinities land where NumPy has them would no longer hold near the largest finite value | No |

## Three machines

The ARM64 figures in this report are from an Apple M1 Pro, the x86-64 figures of [chapter 9]([[ root ]]report/x86-64/) and of fusion on x86-64 from an Intel Core i5-14600KF, and the workloads [over time]([[ root ]]report/history/) from an Apple M4 Max. The techniques are general: they rest on latency, ports, prediction and caches, which every modern processor has. The constants are not. The number of accumulators, the block sizes, the thresholds between paths were all tuned to one core of each architecture by measurement, and another core would want them measured again. The repository contains everything needed to do that: the judge, the specs and the logs. On an Apple Silicon Mac, `uv run judge run <kernel>` reproduces any row of the table above in about half a minute, and on Linux x86-64 any row of chapter 9's.
