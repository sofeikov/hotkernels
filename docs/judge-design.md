# The judge: design

This is a proposal for review. Nothing here is implemented yet. It details phase 1 of [core-design.md](core-design.md).

## What the judge is

The judge is a command-line tool in this repository that takes one kernel and does two things:

1. **Decides whether it is correct.** Does it match NumPy on every input we can throw at it, without touching memory it does not own? This is an automatic pass or fail.
2. **Measures how fast it is.** How does it compare with the naive C version and with NumPy, and is the difference statistically significant? This is a report. Whether a kernel is a win worth shipping is decided by a person reading it.

A coding agent iterating on a kernel runs the judge after every change. Nobody reviews the assembly line by line, so the judge is the only thing standing between a subtly wrong kernel and a user's data. The correctness side has to be strict, and the timing side has to be honest about its own uncertainty.

The judge is a development tool. It is not part of the `hotkernels` package that users install.

## Commands

All commands run through `uv`, so there is nothing to set up beyond cloning the repository.

| Command | What it does | Time budget |
|---|---|---|
| `uv run judge check <kernel>` | Lint and correctness only | About 10 seconds |
| `uv run judge bench <kernel>` | Timing report only | About 1 minute |
| `uv run judge run <kernel>` | Correctness, then the timing report | About 1.5 minutes |
| `uv run judge compare <kernel> --against <git-ref>` | Is the working copy faster than an earlier version of the same kernel? | About 1 minute |
| `uv run judge selftest` | Proves the judge catches known-bad kernels | About 20 seconds |
| `uv run judge leaderboard` | Regenerates the results table | Seconds |

The exit code reflects correctness only: 0 if the kernel is correct, non-zero if not. Speed never fails a run. `check` is fast on purpose: agents run it on every edit and run the slower commands only once `check` passes.

## Layout

```
judge/                 the tool (Python, plus a small amount of C and assembly)
  fixtures/            kernels used only to test the judge itself
kernels/<name>/        one directory per kernel (the contract from core-design.md)
  spec.py
  naive.c
  <arch>/kernel.s      arm64 or x86_64
  <arch>/attempts.md   what was tried on that architecture
prototypes/lazy/kernels/<name>/   the fused kernels of the lazy layer's prototype, laid out the same way
results/               recorded results, committed
.judge/                build output and raw runs, not committed
```

A kernel is looked for by name in `kernels/` and then in `prototypes/lazy/kernels/`. The second holds the kernels of [lazy-fusion-design.md](lazy-fusion-design.md), one per fused expression: they are checked, timed and locked to `main` as any other kernel, and the package, which builds from `kernels/` alone, does not contain them.

The judge is written in Python because NumPy is the reference for correctness. It compiles kernels by calling `clang` directly with flags it controls. There is no build system in the proof of concept.

## The kernel spec

`spec.py` tells the judge how to call a kernel and what the right answer is.

**This format is provisional.** It is the smallest thing that covers the two fixture kernels. When the survey or a real kernel needs something it cannot express, the format changes. Nothing else in the design depends on its details.

A kernel that returns a single value:

```python
import numpy as np
from judge.spec import Kernel, In, Size

def oracle(x):
    return np.argmax(x)

KERNEL = Kernel(
    name="argmax_f32",
    returns="i64",
    args=[In("x", "f32", len="n"), Size("n")],
    oracle=oracle,
    mode="exact",
    min_n=1,   # np.argmax raises on empty input; the kernel is never called with n = 0
)
```

A kernel that writes a variable amount of output:

```python
import numpy as np
from judge.spec import Kernel, In, Out, Size

def oracle(x, mask):
    return x[mask]

KERNEL = Kernel(
    name="compress_f32",
    returns="usize",   # number of elements written
    args=[
        In("x", "f32", len="n"),
        In("mask", "bool", len="n"),
        Out("out", "f32", capacity="n", used="return"),
        Size("n"),
    ],
    oracle=oracle,
    mode="exact",
)
```

- `oracle` is a Python function over the inputs. Its result is the correct answer.
- `mode` is `"exact"` or a tolerance in units in the last place, as defined in the core design, optionally with the scale the unit is taken at.
- A spec can also supply its own input generators when the standard ones are not enough.

From the signature the judge generates the C glue it needs to call the kernel. Kernel authors never write harness code.

### What a spec can express

The first real kernels needed more than the two fixtures do. Each addition below exists because a surveyed kernel could not be written without it.

| Feature | What it does | Needed by |
|---|---|---|
| `Scalar("lo", "f64", -0.5)` | A scalar argument and its default value. Integers go in the integer argument registers and floats in the floating-point ones. The oracle receives the scalars after the arrays: `oracle(x, lo, hi)` | `clip` (bounds), `histogram` (bin count and range), masked assignment (the value) |
| `Kernel(scalar_sets=[ScalarSet("zero_lo", {"lo": 0.0, "hi": 1.0})])` | Further combinations of scalar values to check, and optionally time. See [Scalar sets](#scalar-sets) | `clip`, `histogram`, masked assignment |
| `ScalarSet("byte_span", {"lo": -8, "span": 256}, timed=True, timed_distributions={"spread": fn})` | A timed set with input distributions of its own, timed with that set alone, for inputs that only its scalars admit. See [Scalar sets](#scalar-sets) | `unique_i64` (labels spread over a range of 256) |
| `ScalarSet("ordered", {"queries": 20000}, timed=True, timed_classes={"x": "asc"})` | A timed set whose named inputs are timed in a plain value class of their type instead of random data, for a shape of input callers pass that a kernel could have a path for. Only the timing changes: the check tries every class in every set. See [Scalar sets](#scalar-sets) | `interp` (queries in increasing order) |
| `Kernel(draw_scalars=fn)` | A function that draws one combination of scalar values inside the kernel's domain from a random generator. The judge draws four on every run, from the fresh seed, and checks each as it checks a listed set. See [Drawn scalar sets](#drawn-scalar-sets) | every kernel with scalars |
| `In("test", "i64", len=8)` | An input whose length is fixed and does not follow `n` | `isin` (the set of test values) |
| `In("v", "f64", len="needles")` | An input whose length is the value of an integer scalar, so a kernel can have two lengths that vary independently. See [A second length](#a-second-length) | `searchsorted` (the needles), `interp` (the queries) |
| `Out("counts", "i64", capacity=256)` | An output whose size is fixed | `bincount` |
| `Out("counts", "i64", capacity="nbins")` | An output whose size is the value of an integer scalar, so it changes with the scalar set | `histogram` |
| `Out("out", "i64", capacity=Times(3), used="return", scratch=True)` | An output with a whole number of elements per element of `n`. With `scratch=True` it lends a kernel working memory in proportion to its input: the kernel reports the elements that are its result, they are compared with the oracle, and the rest of the buffer is its to use. See [Scratch output](#scratch-output-writing-inside-the-capacity) | `argsort` (the result and the two buffers a radix sort moves its elements between) |
| `In("a", "f64", prepare=np.sort)` | A function applied to every generated input, for kernels defined only on some inputs. Timing inputs that a distribution supplies do not pass through it | `searchsorted` and `interp` (sorted data); `cumfmax_f64`, `fmax_reduce_f64` and their siblings `cummax_f64`, `fmin_reduce_f64`, `maximum_reduce_f64`, `minimum_reduce_f64`, `fmax_reduce_f32` and `fmin_reduce_f32` (no `-0.0` where a zero is the result: a domain that leaves out the inputs the binding sends to NumPy, where NumPy's builds disagree; for `maximum_reduce_f64` and `minimum_reduce_f64` also, on x86-64 only, every NaN made NumPy's default one, since the binding there sends every NaN result to NumPy) |
| `In("test", "i64", len=8, classes={"padded_3": fn})` | Value classes of one argument alone, tried next to the ones every argument of its type gets, for inputs a caller sends that the general classes do not produce. Each function takes the argument's default random array and returns the array to use. They are checked like any plain class, pairings included, and are not timed | `isin_i64` (test values padded by repeating the first, as the binding pads them) |
| `In("v", "f64", len="needles", draws_from="a")` | One more value class, `from_a`, whose elements are elements of `a` as the kernel receives it. Tried with `a` random and with `a` holding repeated values at every size and in every scalar set. See [Values drawn from another argument](#values-drawn-from-another-argument) | `searchsorted` (needles equal to elements, at every path), `interp` (queries on sample points) |
| `In("a", "f64", prepare=np.sort, unprepared=True)` | The input is also tried without `prepare`, in cases that check memory safety and the calling convention and do not compare the result. A function in place of `True` is applied instead of `prepare`. See [Inputs outside the domain](#inputs-outside-the-domain) | `searchsorted` (arrays that are not sorted), `interp` (sample points that are not increasing, without NaN) |
| `InOut("x", "f64")` | A buffer the kernel modifies in place. It starts as an input and is compared in full with the oracle's result | masked assignment |
| `Kernel(numpy=fn)` | What is timed as NumPy when that is not the oracle. An in-place oracle has to copy its input; the statement a user writes does not | masked assignment |
| `Kernel(numpy_branches=True)` | NumPy's routine takes branches that depend on the data, so its column is timed on fresh inputs of its own, up to 8 MB or 1,024 of them, and not on the kernel's small pool, where the processor would learn its branches. See [NumPy's pool](#numpys-pool) | 19 specs: the float searches, `x[mask]` and masked assignment, the stable `argsort`, `np.arctan2`, `np.isin`, `m.any(axis=1)`, `np.nonzero` of a matrix, `np.unique` with its inverse |
| `mode={"tolerance_ulp": 4, "scale": fn}` | A tolerance measured at a magnitude the spec computes from the inputs, instead of at the size of the result. See [Comparison](#comparison) | float `cumsum` |
| `mode={"tolerance_rel_l2": fn}` | A relative L2 norm tolerance `||got - expected||_2 <= rtol(n) * ||expected||_2` (with gradual-underflow scaling for subnormals and exact zero check on all-zero outputs), for transforms whose individual bins can cancel near zero | `fft_inexact_c128` ([fft-design.md](fft-design.md)) |
| `In("x", "c128")`, `In("tw", "c128", fixed=fn)` | Interleaved `complex128` (`double _Complex`) or `complex64` (`c64`, `float _Complex`) buffers with complex value classes, and derived read-only tables built once per `(n, scalars)` without value-class sweeps | `fft_inexact_c128`, `fft_inexact_c64` |
| `Scratch("scratch", "c128", capacity=fn)` | A caller-provided writable working buffer in its own guarded arena (capacity `SIZE_N`, `Times(...)`, scalar name, or callable `fn(n, scalars) -> int`), checked against out-of-bounds access and never passed to the oracle or compared | `fft_inexact_c128`, `fft_cols_inexact_c128` |
| `In("x", "c128", len=Times("cols"))`, `Out(..., capacity=Times("cols"))` | A buffer whose size is `n` multiplied by an integer `Scalar` argument, for 2D column-wise kernels | `fft_cols_inexact_c128` |
| `Kernel(valid_n=fn, extra_sizes=..., bench_sizes=...)` | Restricts checked and timed sizes to the kernel's size domain, adds domain-specific sizes (such as 2-3-5 smooth integers) to correctness sweeps, and optionally overrides default timing sizes | `fft_inexact_c128`, `fft_smooth_inexact_c128` |
| `mode={..., "exact_on": ["exact_sum"]}` | Value classes on which a tolerance kernel is compared exactly all the same, because on that data any order of its arithmetic gives NumPy's bits. They are tried at every size. See [Exact data for a tolerance](#exact-data-for-a-tolerance) | float `cumsum` (whole numbers whose every sum is exact) |
| `In("x", "f64", edges=fn)` | One more value class, `edges`, whose elements lie on and a few steps either side of the values `fn` computes from the scalars. See [Values at the scalars' edges](#values-at-the-scalars-edges) | `histogram` (bin edges), `clip` (bounds) |
| `In("x", "f64", nan_patterns=())` | Every floating-point input gets six NaN pattern classes by default: a scattered and a positional one for each of `payload`, `negative` and `signalling`, one pattern to an array, compared byte for byte. Pass `nan_patterns=()` or a subset to opt out only where NumPy has no single answer ([issue 272](https://github.com/sofeikov/hotkernels/issues/272)). See [NaNs of several bit patterns](#nans-of-several-bit-patterns) | every float kernel; maxima opt out of patterns outside their domain |
| `Kernel(declines=Declines(when=fn, why=text))` | Lets a kernel decline calls where `when` is true by returning all ones in its integer result register (`SIZE_MAX` for `usize`, `-1` for `i64`; defined as `HK_KERNEL_DECLINED` in the generated header). Refused with `InOut` or an `alias` output. See [Kernels that decline](#kernels-that-decline) | kernels whose fast path hands back inputs such as dirty mask bytes, signalling NaNs, or non-finite sums |
| `Out("out", "f64", alias="x", on=("x86_64",))` | Also checks the kernel with `out` pointing at the same writable buffer as `x` (`alias=true` in a case description). `on=` restricts the capability to the named architectures. See [Aliased outputs](#aliased-outputs) | `clip` in place on x86-64 |
| `Kernel(check_max_n=65537)` | Caps the sizes of the full sweep of cases, for a kernel whose full sweep at millions of elements costs too much, or whose oracle does. Timing still uses the full sweep | `interp` |
| `Kernel(check_max_n=65537, large_checks=True)` | Above the cap, a thin sweep of compared cases up to the judge's largest size: random data, the drawn cases, and every class of the inputs whose length does not follow `n`. See [Above the size cap](#above-the-size-cap) | `interp` (its paths from 262,144 and 1,048,576 sample points) |
| No `arm64/kernel.s` | The kernel is its naive C. `check` verifies the C against NumPy and `run` reports C against NumPy | every kernel before its assembly exists, and kernels shipped as C |

Two limits follow from these and are deliberate:

- **A scalar is tested with the values the spec lists and those its `draw_scalars` draws.** The judge has value classes for arrays and none for scalars. A combination that is in neither is verified only as often as a run happens to draw one near it: four draws a run, inside the domain the spec's function knows of.
- **An in-place buffer is timed on its own output.** After the first repeat the kernel sees the result of the previous one. That is only a fair timing for operations that give the same result when applied twice, which masked assignment is.

### A second length

`np.searchsorted(a, v)` has two lengths that have nothing to do with each other: the sorted array's and the number of needles. A spec has one `Size`. The second length is a scalar that sizes a buffer:

```python
args=[In("a", "f64", prepare=np.sort), In("v", "f64", len="needles"), Out("out", "i64", capacity="needles"),
      Size("n"), Scalar("needles", "usize", 64)],
scalar_sets=[ScalarSet("none", {"needles": 0}), ScalarSet("k17", {"needles": 17}),
             ScalarSet("many", {"needles": 1000}, timed=True)],
```

- **The `Size` is the length that selects the kernel's code path**, here the sorted array's. It gets the whole sweep: every value up to 65, every power of two with its neighbours, five sizes far from a power of two, and the timing sweep.
- **The other length takes the values the scalar sets give it**, and is checked and timed like any scalar: the default set in full, each further set with the thinner sweep, `timed=True` sets with a timing table of their own. The spec lists the values that matter. For a kernel that handles 16, 64 or 128 needles at once those are the counts either side of each width. The timed sets reach every kind of path the second length chooses: a full group (64), several groups and a leftover (1,000), and fewer than any group (15), which those kernels do one needle at a time. `interp_f64` has a fourth, `ordered`: 20,000 queries timed in increasing order, the shape a resampled signal passes, on which NumPy starts each search from the previous query's interval ([issue 237](https://github.com/sofeikov/kernel-arena/issues/237)).
- **A buffer sized by a scalar is placed by that length.** Its guard page sits at its own end, a positional value class (`nan_at@p`) is tried at every index of its own length when that is 65 or fewer, and a case with a length of zero has an empty buffer.
- **The pool of timing inputs is sized by the largest buffer of the call**, so that 1,000 needles against a 16-element array do not get 64 inputs that no longer fit the cache.
- **The oracle receives the scalar** like any other, after the arrays, and can ignore it.

This was chosen over a second `Size` because it adds nothing to the case description, the timing loop or the reports; [two-sizes-design.md](two-sizes-design.md#why-not-a-second-size) has the comparison. What it costs is the first limit above: the second length is verified for the values the spec lists.

Prepared inputs are kept between cases of one size. `prepare=np.sort` used to run for every case, although most cases of a size differ in one argument and share the other's array. The fixed cases therefore come size by size, every scalar set of one size before the next size.

### Values drawn from another argument

A search answers differently on its two sides only for a needle that equals an element of the array. `np.searchsorted(a, v)` and `np.searchsorted(a, v, side='right')` differ there and nowhere else, and `np.interp` picks between the values of repeated sample points there. Value classes are drawn one argument at a time, so random needles against a random array never equal an element. Ties came only from the pairings of plain classes (`ties` with `ties`, `equal` with `equal`), which run in the default scalar set and up to 4,096 elements, and from fresh cases, which stop at 5,000. Both search kernels take a path of their own from 1,048,576 elements, and only with 128 needles or more, which the default set does not have. A mutation run showed a wrong comparison there passes the judge ([issue 48](https://github.com/sofeikov/kernel-arena/issues/48)).

A spec says that one argument's values may be drawn from another's:

```python
args=[In("a", "f64", prepare=np.sort), In("v", "f64", len="needles", draws_from="a"), ...]
```

- **It gives the argument one more value class, `from_<source>`** (here `v=from_a`). Each of its elements is an element of the source as the kernel receives it, after the source's own value class and its `prepare`, at an index drawn at random with replacement. A case description stays reproducible: it names the source's class and the drawn one, and the seed gives the indices.
- **The source is built first**, whatever the order of the arguments: `interp_f64` takes its queries `x` before its sample points `xp`. A source has the same element type as the argument drawn from it, and does not itself draw from another argument. A source with no elements leaves the drawn argument its random data.
- **It is tried wherever the argument's other classes are**: with the source random in the single-argument sweep, against every plain class of the source in the pairings, and in fresh cases.
- **And at every size, in every scalar set, against the source's class of repeated values**: `ties` for floats, `small` for integers. A needle equal to an element with no equal neighbour shows a search's comparison only at the probe that lands on that element. An element in a run of equal ones shows it wherever the run is cut, which is what the first step of a search needs: it compares with one fixed element, `a[p - 1]`, and goes wrong only when elements equal to the needle lie on both sides of it. Above 65,536 elements, where the sweep keeps a few classes per argument and never the drawn one, the drawn class is tried against the random source as well. One memory arrangement per case, rotating, as in the thinner sweep.
- **Prepared arrays are kept for every class of a size**, not only the last one, so that a sorted source is not sorted again for each scalar set.

Where it is used:

| Kernel | Drawn | From |
|---|---|---|
| `searchsorted_f64`, `searchsorted_right_f64` | `v` (needles) | `a` (the sorted array) |
| `interp_f64` | `x` (queries) | `xp` (the sample points) |

What it costs, measured on the Apple M1 Pro with other jobs running beside it (load average 7 to 15), in alternating runs of the judge on `main` and with this change:

| Kernel | Cases | `judge check` | Peak memory |
|---|---|---|---|
| `searchsorted_f64`, `searchsorted_right_f64` | 141,872 to 145,599 (324 of the new ones above 65,536 elements) | 18.2 s to 14.5 s | 618 MB to 890 MB (`searchsorted_f64`) |
| `interp_f64` | 155,063 to 157,062 | 15.4 s to 13.1 s | |

The check got faster although it runs more cases: keeping the sorted arrays of every class of a size, rather than the last one, saves sorting them again for each scalar set, and that was most of the time before. The same arrays are the extra memory.

What the mutation run showed, with the comparison of one part of a kernel put back to the other side's (the tables are in the kernels' `attempts.md`):

| Kernel | Part | Before | After |
|---|---|---|---|
| `searchsorted_right_f64` | First step of the long-array path (`Lbig_init`) | Passes | Fails: `n=1048577 scalars=k128 a=ties v=from_a` |
| `searchsorted_right_f64` | Later steps of it (`Lbig_probe`) | Passes | Fails: the same case |
| `searchsorted_f64` | `Lbig_init` | Passes | Fails: `n=2097151 scalars=k128 a=ties v=from_a` |
| `searchsorted_f64` | `Lbig_probe` | Passes | Fails: `n=1048577 scalars=k128 a=ties v=from_a` |
| `interp_f64` | Later steps of the 64-query search, and the sixteen-query count | Pass every fixed case; caught by a fresh case in nine runs of ten | Fail on a fixed case: `x=from_xp xp=ties` at 64 and 16 points |
| `interp_f64` | First step of the 64-query search | Passes | Passes, and cannot fail: see below |

`interp_f64`'s first step is not a gap. When it takes the lower window for a query equal to `a[p - 1]`, the search ends at `p`, inside the run of equal sample points; the interpolation then divides by a zero width, the result is NaN, and the kernel recomputes that query by the reference's own steps. Every outcome is right, so no input can tell the mutation apart.

Why this and not the issue's other option, the pairings of plain classes extended to one large size per path boundary: the pairings run in the default scalar set, and the long-array path is not reached there; extending them to every set multiplies eleven classes of each argument at sizes where an array takes tens of milliseconds to build. And no pairing of plain classes gives a needle equal to an element of random data.

Why a keyword and not a function in `classes`: those functions take the argument's own random array. Drawing needs another argument's finished array and a random generator, and the judge has to know the dependency to build the arguments in order and to pick the source's class. One recipe covers the three kernels; a function form can follow when a kernel needs another.

What it does not give: a needle equal to `a[p - 1]` when the array has no repeated values comes up only by chance, at about one needle in `n`. The first step of a search is checked on ties through the `ties` source, not through random data.

### Inputs outside the domain

`prepare` keeps a kernel's inputs inside the domain where its answer is defined: `np.sort` for a search. Some callers leave that domain with nothing to stop them. NumPy documents `np.searchsorted` and `np.interp` for sorted input and does not check it, and neither does the binding, since a check would cost a pass over the array on every call ([two-sizes-design.md](two-sizes-design.md#inputs-outside-the-kernels-contracts)). On an unsorted array the result is meaningless, NumPy's included, but the kernel must still stay inside its buffers. The judge used to run these kernels on sorted data only, so that was held by construction and by a one-off run outside it ([issue 40](https://github.com/sofeikov/kernel-arena/issues/40)).

A spec says that an input is also to be tried without its `prepare`:

```python
args=[In("a", "f64", prepare=np.sort, unprepared=True), In("v", "f64", len="needles", draws_from="a"), ...]
```

- **`True` passes the generated data as it is. A function is applied in place of `prepare`**, for the part of the domain the binding does enforce. `interp_f64` declares `unprepared=_without_nan`: its sample points are left in the order they were generated, with their NaNs replaced, because the binding reads them for NaN and sends such a call to NumPy, and a kernel never sees one.
- **The cases come after the fixed ones and before the fresh ones**, and name the argument: `n=16 arr=end seed=1 unprepared=a a=desc v=random`. `--case` reruns one, as any other.
- **Sizes:** every size up to 17, and every power of two from 32 to about four million with one less and one more; above 65,536 only the two neighbours, one below the power and one above it. These are the sizes where the search kernels change path: 16, 64, 65,536, 262,144, 524,288 and 1,048,576 elements. And the five sizes far from a power of two of [Above 65,536 elements](#above-65536-elements), one between each two of those paths. `check_max_n` does not apply, because what it spares, the oracle, is not run.
- **In every scalar set**, so with every needle count the spec lists.
- **Values:** every plain value class of the argument's type up to 65,536 elements, random above. Each class is tried twice: with the other arguments random, and with every argument that draws from this one taking its drawn class (`v=from_a`), so that some needles equal elements of the unsorted array.
- **One memory arrangement per case,** alternating between `end` and `start`, so each kind of overrun meets a guard page.
- **What is checked:** a read or write outside a buffer faults, a write to an input faults, the registers the kernel must preserve are compared as in every case, and an output that reports how much of it was used (`used="return"`) must report no more than its capacity and, unless it is scratch, leave the rest untouched. The output's values and the return value are not compared, and the oracle is not called.
- **`naive.c` runs them too.** A reference that faults on an unsorted array fails as `reference`, as for any other case.
- **Fresh cases do not include them.** The fixed ones are enough to reach every path at every boundary, and the fresh cases' job, a kernel fitted to the fixed cases, does not arise for a result nobody compares.

Where it is used:

| Kernel | Unprepared | Cases added | Time they take |
|---|---|---|---|
| `searchsorted_f64`, `searchsorted_right_f64` | `a`, as generated | 15,576 each | 2.3 s (`searchsorted_f64`) |
| `searchsorted_f32`, `searchsorted_right_f32` | `a`, as generated | 32,450 each (25 scalar sets) | 3.6 s (`searchsorted_f32`) |
| `searchsorted_i64`, `searchsorted_right_i64` | `a`, as generated | 10,592 each | |
| `interp_f64` | `xp`, as generated with its NaNs replaced by zero | 11,466 | 3.6 s |

The times were taken with one value class fewer for the float kernels (14,304, 29,800 and 10,530 cases), before [`exact_sum`](#exact-data-for-a-tolerance), and are those of the process that runs the kernel, on the Apple M1 Pro with a load average of 50 to 60 from other jobs; the reference runs the same cases at the same time in a process of its own. Under that load, `judge check searchsorted_f64` took 28.3 s with them and 30.2 s on `main` without them, which is to say the difference was lost in the noise.

An input whose domain the binding enforces needs none of this. The specs of `cumfmax_f64` and of the maximum and minimum reductions also have a `prepare`, which leaves out a negative zero where a zero is the result; the binding sends exactly those calls to NumPy, so no kernel meets that input.

Why the judge's cases and not a separate test: the one-off run that came before this checked the kernels as they were then, and nothing ran it again when a kernel changed. A case of the judge runs on every `check`, against every kernel that declares the input, with the guard pages, the read-only inputs and the register check the judge already has. Why a field of the case and not a value class: a value class says how data is made, and the unprepared runs need every class of the type made without the last step, and must also tell the worker not to compare. That is a second axis, as the scalar set is.

What it does not give: a statement about the result. An unsorted array gives NumPy one meaningless answer and the kernel another, and nothing here compares them. And only an argument the spec declares is tried: an input whose domain is narrower than what callers can send, and whose spec says nothing, is still tried inside its domain alone.

### Scalar sets

A scalar often chooses a path through the kernel. `clip` takes a two-operation path unless a bound is a zero of the wrong sign, and `histogram` trusts its first bin estimate only when the bin count and range pass a check at entry. A kernel tested with one value of its scalars is tested on one of those paths. The first version of the judge did that, and it hid two things in `clip` that were found by other means: the reference disagrees with NumPy for reversed and NaN bounds, and the kernel is fast for some bounds only.

A spec therefore lists further combinations:

```python
KERNEL = Kernel(
    name="clip_f64",
    returns="void",
    args=[In("x", "f64"), Out("out", "f64"), Size("n"), Scalar("lo", "f64", -0.5), Scalar("hi", "f64", 0.5)],
    oracle=lambda x, lo, hi: np.clip(x, lo, hi),
    scalar_sets=[
        ScalarSet("zero_lo", {"lo": 0.0, "hi": 1.0}, timed=True),
        ScalarSet("neg_zero_hi", {"lo": -1.0, "hi": -0.0}),
        ScalarSet("infinite", {"lo": float("-inf"), "hi": float("inf")}),
    ],
)
```

- **Sets, not value classes.** Scalars are rarely independent: a lower bound must not exceed the upper one, and a bin count belongs to a range. Classes drawn per scalar would mostly produce combinations outside the kernel's domain. A set names one valid combination; a scalar it leaves out keeps its default.
- **The default set** is every `Scalar`'s own value. It always exists and gets the full sweep of cases, exactly as before, so a kernel without scalar sets runs the cases it always ran.
- **Every further set gets a thinner sweep:** every value class at the same sizes (less the exact powers of two above 65,536), but one memory arrangement per case instead of six, three indices per positional class instead of all, and no pairings of classes. What has to be shown is that each path handles every size and every kind of value; the default sweep has already shown the rest. A set costs about 2,700 cases and under a second for a one-input kernel.
- **Fresh cases** draw their set at random from all of them.
- **A case names its set:** `n=17 arr=end seed=1 scalars=zero_lo x=zeros`. The field is left out for the default set.
- **The reference is checked on every set too.** A `naive.c` that disagrees with NumPy for a listed combination fails as `reference`, which is how a wrong reference for some bounds would now be caught, provided the combination is listed.
- **`timed=True`** adds a full timing sweep with that set, reported as its own table (`random, scalars=zero_lo`) and included in the overall figure. `compare` times it as well, so an edit that helps one set of scalars and hurts another shows both. Each timed set adds about half a minute to `run` and `compare`, so they should be few. The timing loop takes the scalars as arguments; they are not compiled into it.
- **`timed_classes={"x": "asc"}`** times the named inputs of a timed set in a value class instead of random data: the array the check's case `x=asc` of that size and seed gets. It is for a shape of input that callers pass with those scalars and that a kernel could have a path for, which random data never reaches: `np.interp` with its queries in increasing order is NumPy's fast case, and without such a set `compare` could not see a path for it. The class must be a plain class of the argument's type; a positional class needs an index, and the drawn and edge classes depend on other arguments or the scalars. The table keeps its name (`random, scalars=ordered`); the set's name says what is different. Only the timing changes. The check tries every class, `asc` among them, in every set already. The set needs `timed=True`, and a spec with `distributions` cannot have one, since those supply every timing input.
- **`timed_distributions={"spread": fn}`** gives a timed set input distributions of its own, timed with that set alone, as tables named `spread, scalars=byte_span`. A spec's `distributions` are timed with every timed set, so each must be valid input for every timed range of scalars; a shape of input that only one set admits had no way in. `unique_i64` is the case: its default range is ten values, and labels spread over the whole of `byte_span`'s range of 256 values, how a caller reaches such a range, were not timed at all, so `compare` never saw the x86-64 kernel's table behind its window ([issue 241](https://github.com/sofeikov/hotkernels/issues/241)). The kernel's own distributions are timed with the set too. The set needs `timed=True` and a spec with `distributions`, and the names must differ from those; a function per name, as `distributions` takes. It is `timed_classes` for a spec that builds its timing inputs itself. A selftest step builds a probe spec with such a set and confirms that the set's distribution is timed with it alone and makes the set's inputs, that the kernel's own is timed with every set, and that the format refuses one on a set that is not timed, on a spec without distributions, and under a name the kernel's distributions use.

What this does not give on its own: a combination nobody listed. [Drawn scalar sets](#drawn-scalar-sets) are what reach those. The array data used not to follow the scalars either; the next section is what does that.

### Values at the scalars' edges

A scalar chooses where the answer changes, not only which path computes it. `histogram` counts an element in one bin or the next by where it sits against a bin edge, and `clip` keeps an element or replaces it by where it sits against a bound. The judge's data is random and seldom lands within rounding distance of an edge: `histogram` was checked with sixteen bin counts and ranges and almost never had an element on one, and its two ranges at the top and bottom of float64 had no element inside them at all, apart from the largest magnitude on the outer edge. A review placed values on and within four steps of every edge outside the judge ([issue 11](https://github.com/sofeikov/kernel-arena/issues/11)). The judge now does it:

```python
args=[In("x", "f64", edges=bin_edges), Out("counts", "i64", capacity="nbins"), Size("n"), ...]

def bin_edges(nbins, lo, hi):
    return np.histogram_bin_edges(np.empty(0), bins=nbins, range=(lo, hi))
```

- **`edges` is a function over the scalars**, which it receives as the oracle does, and returns the values where the answer changes. For `clip` that is the two bounds; for `histogram` the edges NumPy computes, so that the data is placed where NumPy's own rule for an element on an edge decides.
- **It gives the argument one more value class, `edges`** (`x=edges`). Each element is an edge chosen at random, rounded to the argument's type and moved by a whole number of floating-point steps from -4 to 4, so one element in nine sits on an edge exactly and the rest on either side of one. A step up from the largest finite value is an infinity, which is the value next to it.
- **It is tried in every scalar set**, since the class is made from the set's scalars: in the full sweep of the default set and the thinner sweep of every other, the drawn ones included, at every size up to 65,537, and in fresh cases. Above that it takes its turn among the argument's classes, at one or two sizes in each scalar set ([Above 65,536 elements](#above-65536-elements)).
- **Only for a floating-point argument of a kernel with scalars.** A step is a floating-point step; an integer kernel's thresholds are already reached by its classes of extremes and small values.
- A selftest step builds a histogram spec with `edges` and confirms that in every scalar set, at every size up to 4,097, there is a case of the class, that every element lies within four steps of an edge, and that from 200 elements up some lie on an edge and, where the edges are more than eight steps apart, some on each side of one. Edges closer than that, as a drawn range a few steps wide has, leave no value between them that is nearer to neither. That includes the range that ends at the largest float64, and four sets the spec draws from a fixed seed.

| Kernel | Edges | Cases added |
|---|---|---|
| `histogram_f64` | Every bin edge, in each of its 16 scalar sets | 1,813 |
| `clip_f64`, `clip_f32` | The two bounds, in each of their 12 scalar sets | 1,433 each |

What it found, with an old kernel put back: the `histogram_f64` that review caught overflowing at the top of float64 ([Values at the scalars' edges](#values-at-the-scalars-edges) is what that review asked for). Its entry check compared two products that both overflow to infinity for a range near the largest float64, and passed for ranges where its proof does not hold. The kernel as it was before the fix (commit `54bd18fe`) passes all 65,533 cases of the judge on `main`, including the `top_of_range` set added since, because the only values in that range were the largest magnitude on its outer edge. With the `edges` class it fails at the 2,260th case, `n=4 arr=start seed=1 scalars=top_of_range x=edges`: an element counted in bin 764 that belongs to the next.

What it does not give: a kernel's own thresholds that do not follow from the scalars. `histogram_f64` decides from the fractional part of a bin position whether its estimate needs checking (from 2<sup>-12</sup> of a bin), and a value placed at that distance from an edge is many steps from it. And on its own it gives the scalar sets that are listed: a combination nobody wrote down, such as a range near the top of float64 that is wider than the one listed, needs the next section.

### Drawn scalar sets

A list of scalar sets covers the combinations its author thought of. The `histogram_f64` overflow needed a range near the largest float64: `huge_range`, `(-1e300, 1e300)` with 33 bins, does not reach it, and it was found in review by drawing ranges at random, in under three minutes ([issue 418](https://github.com/sofeikov/kernel-arena/issues/418)). The judge now draws as well:

```python
DRAWN_BINS = (1, 10_000)

def draw_scalars(rng):
    lo, hi = float_range(rng, np.float64)
    nbins = log_uniform_int(rng, *DRAWN_BINS)
    while nbins > 1 and not (np.diff(np.linspace(lo, hi, nbins + 1)) > 0).all():
        nbins //= 2
    return {"nbins": nbins, "lo": lo, "hi": hi}

KERNEL = Kernel(..., scalar_sets=SCALAR_SETS, draw_scalars=draw_scalars)
```

- **The spec draws, the judge decides how many.** `draw_scalars(rng)` takes a NumPy `Generator` and returns one combination, as a listed set gives one: a dict of scalar values, where a scalar left out keeps its default. It knows the kernel's domain and stays inside it, as a listed set must: `lo < hi` and a finite width, a bin count whose edges are strictly increasing, `lo <= hi` and no NaN for `clip`, a `ddof` bottleneck accepts. The domain is the one the binding sends; NumPy raises or warns on the rest, and the call is NumPy's.
- **Four sets a run, from the fresh seed.** Set `i` of a run is drawn from `default_rng([seed, i])`, so the same seed draws the same sets. They are new on every run, as the fresh cases are, and the seed `check` prints reproduces them.
- **A case names its set by its seed and number:** `n=17 arr=end seed=1 scalars=drawn:1946560108:2 x=edges`. `--case` draws it again from the name, and the case runs exactly as it did. A listed set's name is a plain identifier, so it cannot be taken for one.
- **Each drawn set is checked as a listed one is:** the thinner sweep at every size, after the listed sets of each size, so that the arrays of a size serve both; the `edges` class, the drawn needles and the unprepared cases where the spec declares them; the thin sweep above the cap in a spec with [`large_checks`](#above-the-size-cap); and a share of the fresh cases, which draw their set from the listed and drawn ones together. The reference is checked on them too, so a `naive.c` that disagrees with NumPy for a drawn combination fails as `reference`.
- **Drawn sets are never timed.** A timing table belongs to a set that is the same on every run, and `compare` compares two runs.
- **The extremes on purpose.** `judge/draws.py` holds what the specs' functions are made of: counts whose scale is uniform from one to many thousands (`log_uniform_int`), so that 1 is as likely as 1,000; floats whose bits are random, every binade as likely as any other, and a quarter of the time a special value, a signed zero, an infinity, the largest finite or the smallest denormal (`any_float`); and finite ranges of seven kinds (`float_range`): near zero, between two random values, at the top or bottom of the type from a few hundred steps wide to as wide as the value itself, across zero up to half the largest value either side, among the denormals, and a few steps wide anywhere.
- **A draw is checked before it is used.** The format draws 64 sets from a fixed seed when the spec is loaded and refuses the spec if one names an unknown scalar, gives an integer scalar a value that is not a whole number of its type, or makes a buffer negative. An `f32` scalar is rounded to float32 when it is drawn, so that the oracle, the edges and the kernel receive one number.

Every kernel whose spec has scalars draws them:

| Kernels | What is drawn |
|---|---|
| `histogram_f64` | A range of any of the seven kinds, and from 1 to 10,000 bins, halved until the edges are strictly increasing |
| `clip_f32`, `clip_f64` | Two bounds of any value but NaN, in order, a zero of random sign 15% of the time; or an ordinary range; equal bounds one time in ten. `lo` may be +0.0 with `hi` -0.0, which the binding sends |
| `maskfill_f32`, `maskfill_f64` | Any value of the type, `np.nan` among the specials |
| `bincount_i16`, `bincount_i64` | From 1 to 131,072 counters |
| `unique_i64`, `unique_counts_i64`, `unique_inverse_i64` | A span from 1 to 131,072 and a start near zero, near either end of int64, or anywhere; a range that wraps past the largest int64 only where the kernel defines one |
| the six `searchsorted` kernels, `interp_f64` | From 0 to 5,000 needles or queries |
| `any_cols_bool` | From 1 to 5,000 columns |
| `any_rows_bool`, `nonzero_2d_bool` | From 1 to 2<sup>40</sup> columns, most of them more than an array the judge makes has |
| `nanmax`, `nanmin`, `nanmean` and `nanstd`, each `_rows_f64` and `_cols_f64` | A width (up to 4,096 for a kernel with one result per column, 2<sup>20</sup> otherwise) and a row step: rows that touch, rows with a gap of up to 1,000, rows that overlap (each element in at most 128 rows, which bounds the work of a call), or a step so long that one row fits. For `nanstd`, a `ddof` of either sign up to the size of a C int |
| `nanstd_all_f64` | A `ddof` of either sign up to the size of a C int, all bottleneck takes |
| `nanvar_f64` | A `ddof` of either sign up to 2<sup>32</sup>, all the binding takes |
| the 49 fused kernels of the lazy layer (`prototypes/lazy/kernels/`) with scalars | Any float64 per number (`any_float(..., nan=True)`), with any NaN replaced by `DEFAULT_NAN` on the 48 specs whose domain is `one_nan` (`fuse_where_le_f64` takes any NaN directly) |

The 49 fused kernels of the lazy layer (`prototypes/lazy/kernels/`) with scalars — 41 written by `prototypes/lazy/make_kernel.py` (via `prototypes/lazy/templates/kernel_spec.py.j2`) and 8 written by hand — all draw their numbers as well ([issue 425](https://github.com/sofeikov/hotkernels/issues/425)). All 49 pass `judge check` on ARM64; on x86-64, 48 pass and the 49th (`fuse_mul_s_mul_v_mul_abs_mul_s_v_add_mul_v_v_sub_s_v_f64`) still fails its pre-existing `scalars=nan_s1` reference check, documented in its `x86_64/attempts.md`.

What it costs, on the Apple M1 Pro: four thin sweeps per kernel, each as large as a listed set's, and a few seconds. The times are those of `judge check --unlocked`, four kernels at a time, against `origin/main` without drawn sets, the drawn runs averaged over four seeds. Every one of the four runs passed on all 30 kernels.

| Kernel | Cases on `main` | Cases with drawn sets (one run) | Seconds on `main` | Seconds with drawn sets |
|---|---|---|---|---|
| `histogram_f64` | 69,159 | 81,963 | 18 | 20 |
| `clip_f32`, `clip_f64` | 56,355 | 69,159 | 8, 9 | 10, 10 |
| `maskfill_f32`, `maskfill_f64` | 54,835 | 71,823 | 11, 12 | 13, 14 |
| `bincount_i16`, `bincount_i64` | 16,425, 17,288 | 22,509, 23,752 | 4, 4 | 5, 6 |
| `unique_i64`, `unique_counts_i64`, `unique_inverse_i64` | 21,573, 24,995, 48,802 | 28,417, 31,839, 61,398 | 6, 6, 11 | 7, 8, 15 |
| `searchsorted_f64`, `searchsorted_right_f64` | 166,033 | 197,105 | 24, 25 | 27, 35 |
| `searchsorted_f32`, `searchsorted_right_f32` | 266,352 | 297,424 | 29, 30 | 32, 39 |
| `searchsorted_i64`, `searchsorted_right_i64` | 74,036 | 86,154 | 14, 18 | 20, 22 |
| `interp_f64` | 171,933 | 211,567 | 23 | 29 |
| `any_cols_bool`, `any_rows_bool` | 40,357, 27,806 | 44,921, 32,370 | 6, 6 | 6, 6 |
| `nonzero_2d_bool` | 28,947 | 33,511 | 7 | 8 |
| `nanmax`, `nanmin`, `nanmean` `_rows_f64` | 166,738 | 179,162 | 35 to 38 | 36 to 38 |
| `nanmax`, `nanmin`, `nanmean` `_cols_f64` | 163,632 | 176,056 | 39 to 44 | 42 to 43 |
| `nanstd_rows_f64`, `nanstd_cols_f64` | 179,162, 176,056 | 191,586, 188,480 | 59, 71 | 62, 78 |
| `nanstd_all_f64`, `nanvar_f64` | 33,072, 36,867 | 45,448, 51,123 | 6, 6 | 7, 8 |
| All 30 | | | 648 | 729 |

These figures were taken before the large cases above the cap came in. With both, `interp_f64` checked 214,297 cases in a run, 192 of them drawn sets above the cap, in 26 seconds, before the classes in turn above 65,536 ([Above 65,536 elements](#above-65536-elements)) added more. The case count of a drawn run changes from run to run where a scalar sizes a buffer, since a positional class is tried at every index of a buffer of up to 65 elements.

What it finds, with an old kernel put back: the `histogram_f64` from before the overflow fix (commit `54bd18fe`), checked against its spec with the two listed sets at the ends of float64, `top_of_range` and `bottom_of_range`, taken out, so that only a drawn set can reach the overflow. It failed in 3 of 40 runs, each on a range that starts at or just above the most negative float64 and is 10<sup>298</sup> to 10<sup>299</sup> wide, with 1,213 to 5,557 bins, and each on the `edges` class: `n=10 arr=mid1 seed=1 scalars=drawn:63352:2 x=edges`, 5,557 bins from -1.797693134862199e308, an element counted in bin 861 that belongs to the next. A run takes 14 seconds, so repeated checks find it in about three minutes, as the review's random search did; a single check, about one time in thirteen. The kernel of today passes all four runs of every changed spec. No drawn set has found a fault in any current kernel on ARM64.

What it does not give: a combination is tried only when a run draws it, so a rare one is found over many runs, not on each. A drawn set gets the thinner sweep, not the full one. And the draws reach the domain the spec's function knows of: a combination outside it, such as a reversed pair of bounds the binding does not send, is no more tried than before.

### Above the size cap

`check_max_n` stops the full sweep of cases at a size the spec gives. `interp_f64` stops at 65,537 sample points, and its kernels change path above that: from 262,144 points with 512 queries or more on x86-64, from 1,048,576 on arm64. Those paths were compared with the reference outside the judge, once each, without guard pages. Its unprepared cases reach 4,194,305 points, but compare nothing ([issue 421](https://github.com/sofeikov/kernel-arena/issues/421)).

The cap was put there because `np.interp` was thought too slow to be the oracle at millions of points. It is not. Measured on the Apple M1 Pro, it takes 0.18 ms on 1,048,576 sample points and 0.16 ms on 4,194,304, with 64 queries, and 1.4 ms and 1.9 ms with 1,000. What costs is building, sorting and placing arrays of millions of elements, about 0.2 s for four million, over the many cases of the full sweep in nine scalar sets. Without the cap the check runs 1,848 more cases and took 29.0 s instead of 15.2 s, in consecutive runs at a load average of about 3.

A spec can ask for a thin sweep of compared cases above its cap:

```python
KERNEL = Kernel(..., check_max_n=65537, large_checks=True)
```

- **Sizes:** every size of the full sweep above the cap, less the exact powers of two above 65,536, up to 4,194,305. Above 65,536 that leaves one less and one more than each power of two, which lie either side of every path boundary at a power of two, as in the thinner sweep of a scalar set, and the five sizes far from a power of two.
- **In every scalar set, the default one and the run's [drawn ones](#drawn-scalar-sets) included,** the thinner sweep a further set gets at that size. Above 65,536 that is each input's `random` class, any class of the spec's `exact_on` and the one class whose turn it is, a positional one in the middle ([Above 65,536 elements](#above-65536-elements)), with the other inputs random, and each drawn argument taking its drawn class against the source's repeated values and against a random source: for `interp_f64`, random queries and queries on sample points, single and repeated.
- **In the default set and every timed one,** each input whose length does not follow `n` also gets every value class, and every positional class at its first, middle and last index. Such an input is sized by a scalar or fixed, so it costs nothing to vary at any `n`, and it is what a large-array path handles one element at a time: queries outside the sample points, NaN and infinite ones reach `interp_f64`'s large paths only this way, since random data never leaves the range of millions of sample points. The timed sets are the ones a spec marks as taking a path of their own: `interp_f64`'s `many` is the one with 1,000 queries, which takes x86-64's chunks of 512, `k15` the one with 15, which takes ARM64's one query at a time, and `ordered` the one with 20,000, the most queries any set gives.
- **One memory arrangement per case,** as in the thinner sweep. A case two sweeps give alike is run once.
- **They are ordinary cases.** They come after the fixed cases and before the unprepared ones, are compared with the oracle, and are rerun from their description with `--case` like any other: `n=1048577 arr=start seed=1 a=random v=random`. The description has no field for them, because nothing about a case says it is above the cap but its size.
- **`naive.c` runs them too,** so the reference is compared with NumPy above the cap as well.
- **It needs `check_max_n`.** Without a cap every size is compared already, and the spec is refused.

Where it is used:

| Kernel | Cap | Cases added | Time they take |
|---|---|---|---|
| `interp_f64` | 65,537 sample points | 3,326, and about 109 for each drawn set: 434 a run. 667 of them came with the timed set `ordered`, and 2,659 before it. Before the [classes in turn](#above-65536-elements), 1,617 and 48; 1,222 when the times were taken, the other 395 came with `k15` being timed | `judge check` from 22.0 s to 25.1 s at a load average of 4; from 27.6–28.9 s to 34.9–36.0 s in three alternating pairs at 15 to 19 |
| `rank_u8` (fixture) | 1,025 elements | 2,251 | |

Only `interp_f64` among the real kernels has a cap. The fixture `rank_u8` has one because its oracle compares every needle with every element; its broken variant `large_path` counts one too many from 1,048,576 elements on, as a large-array path that gives a wrong value would. Without these cases it passes all 21,064 cases of the judge, the fresh ones included, since they stop at 5,000 elements; with them it fails at `n=1048577 arr=start seed=1 a=random v=random`.

Why NumPy and not `naive.c` above the cap, the issue's other option: the oracle is not what the cap spares, so nothing is saved by replacing it, and a reference compared with NumPy only below the cap would move the gap rather than close it. The worker also runs one library per process; comparing two in one would be machinery of its own. Why not simply remove `interp_f64`'s cap: the full sweep above it is the same random data in more arrangements and positional classes in the arrays of sample points, which choose nothing in the path, at twice the time of the check. The thin sweep keeps what reaches the paths.

What it does not give: every class of the inputs that follow `n` at every size. Above 65,536 they take one class in turn at each size, as [the next section](#above-65536-elements) describes, so infinite or extreme sample points meet `interp_f64`'s large paths at one or two sizes in each scalar set, not at all of them. And the further scalar sets that are not timed get the thin sweep only: `interp_f64`'s sets of 17 and 63 queries meet NaN queries in its large paths when the turn of a size gives the queries `nan_some`, `nan_all` or `nan_at`, and not otherwise.

### Above 65,536 elements

Building arrays of millions of elements, and sorting those a spec sorts, is most of what a check costs, so above 65,536 elements the sweep keeps few cases. Until [issue 420](https://github.com/sofeikov/kernel-arena/issues/420) it kept each argument's `random` class, any class of the spec's `exact_on`, and in the default set its first positional class at the first and last index; and it ran only at the powers of two and their neighbours. A path that starts at a large size therefore never met a special value in the middle of an array, nor any class but random data and one positional class: `searchsorted_f64`'s path from 1,048,576 elements, the count kernels' paths above 16 MB, `clip`'s non-temporal loop. And no kernel was run at a size whose leftovers and search depth are not those of a power of two.

The judge now does three more things there:

- **Classes in turn at each size.** At each size above 65,536, each argument keeps `random` and the classes of `exact_on`, and takes more of its classes in a fixed rotation. The turn is the size's: it counts the sizes of the thinner sweep above 65,536 that lie below it (`large_turn`), 18 turns in all, and a power of two takes its upper neighbour's.
  - **The default set takes two:** the next of its other plain classes, and the next of its positional classes. The longest list of plain classes any argument has is 17 (`argsort_f64`'s, with its own classes) and of positional ones 7, so every class meets a large size there, `argsort`'s included, which has no other set.
  - **Every further set takes one:** the plain and positional classes rotate as one list. For a float input without classes of its own that list has 18 classes, one per turn, so each set meets every class. Every set of a size takes the same one, and a sorted array built for one serves them all from the cache of prepared arrays. Three inputs have a longer list: `clip`'s and `histogram`'s `x`, with `edges` (19), and `nanvar_f64`'s (23). For them the sets take turns among starting points one place apart, as many as the classes beyond the turns and one more (two for `clip` and `histogram`, six for `nanvar_f64`), so that no class is the one every set misses: each set meets all but one (five for `nanvar_f64`), and the sets between them meet every class. A size then prepares at most that many arrays of the argument for all its sets.
  - **Above a spec's cap** the rotation starts at the first size above it and has as many turns as sizes there: 17 for `interp_f64`, whose inputs have 18 classes each, so there the sets, the default one included, alternate between two starting points, and each meets all but one.
  - A drawn class is left out of the rotation, since it is tried above 65,536 against a random source and against repeated values already ([values drawn from another argument](#values-drawn-from-another-argument)).
- **The positional element in the middle.** The default set places its first positional class and the one in turn at the first, middle and last index; a further set places the positional class its turn gives in the middle. Before, a further set had no positional class above 65,536. The middle is what neither end reaches: a path that starts well into the array.
- **Five sizes far from a power of two:** 200,003, 400,037, 777,777, 1,500,000 and 3,000,001, one between each two sizes where the search kernels change path on one architecture or the other (65,536, 262,144, 524,288 and 1,048,576) and two above the last. Their remainders modulo 64 are 3, 37, 49, 32 and 1. They are in every sweep that runs at large sizes: the full one, the thinner one of every further set, the [large cases above a cap](#above-the-size-cap) and the [unprepared cases](#inputs-outside-the-domain). The thinner sweeps leave out exactly the powers of two above 65,536 (`is_large_power`), so 1,500,000, an even size, stays in them.

Why one class a further set and not two, and why the turn is the size's: the cost. What a large case costs is building its arrays and, for some kernels, the oracle: NumPy's `nanstd` over columns takes about 110 ms per call at 4,194,305 elements, so `nanstd_cols_f64`'s 25 sets pay for every case added to each. A first version gave every further set a plain and a positional class in turn, three cases per size where it had one, and took `nanstd_cols_f64`'s check from 58–74 s to 164 s. One class per set is what the issue asked for. And a rotation by set would have each set sort a new array of millions of elements for the search kernels, where the size's turn sorts one: shifting every set of `interp_f64` one place from the last, whose sample points are sorted, took its check from 25 s to 40 s, and alternating between two starting points to 34 s.

A fixture shows what it catches: `argmax_f32`'s variant `last_tie_large` takes the last of several tied maxima from 1,048,576 elements on, as a large-array path that merges partial results in the wrong order would. Random data has no tied maximum, and a single NaN decides the answer by itself, so it passed every case of the judge before; it now fails at `n=1048576 arr=end seed=1 x=equal`. `running_sum_f32`'s variant used to leave out the element at index n / 2, which the new `nan_at` in the middle would also catch, by its NaN, without the exact cases the fixture is there to prove; it now leaves out the element at n / 2 + 1, and still passes every case when its spec's `exact_on` is taken out.

What it costs, on the Apple M1 Pro: `judge check --unlocked`, `main` and this change alternately, back to back, one at a time under `nice -n 19`. The machine was not quiet; the one-minute load average is given for each pair, and from more than one pair the range.

| Kernel | Cases | Large cases (above 65,536) | Seconds, `main` | Seconds, this change | Load |
|---|---|---|---|---|---|
| `searchsorted_f32` | 295,429 to 299,093 | 2,824 to 6,205 | 28 | 34 | 7.6–7.7 |
| `interp_f64` | 215,613 to 216,908 | 1,550 to 2,715 | 25, 28 | 34 | 2.9–5.0 |
| `nanstd_cols_f64` | 188,480 to 189,874 | 778 to 2,172 | 57, 60 | 110, 116 | 3.0–4.2, 27–35 |

The large cases double or nearly triple, and so does what they cost; most kernels spend little of their check there. `nanstd_cols_f64` spends the most, because its oracle is slow and it has 25 sets, and it is checked as naive C only on ARM64, where it has no assembly. The other kernels with many sets and a slow oracle, the `nanmax`, `nanmin`, `nanmean` and `nanstd` `_rows` and `_cols` kernels, are alike. With this change every ARM64 kernel passes, and `judge check` of all 71, one after another under `nice -n 19` at a load average of 2 to 21, took 1,196 s; the eight of those kernels took 57 to 111 s each, and every other kernel 46 s or less. The `interp_f64` pairs were taken before `k15` became one of its timed sets; with it, it checked 218,124 cases in 29 s at a load average of 2.1.

What it does not give: every class at every large size. A class meets one or two sizes in each scalar set, so a path wrong on one kind of data at one size only, say NaN at exactly 4,194,305 elements, is caught where the turn brings NaN there and not otherwise. No pairings of classes of two arguments above 4,096, as before. And a further scalar set places a positional element in the middle only, not at the ends.

### Why a Python file

The oracle is Python code, so a Python file per kernel exists either way. Putting the signature in the same file means one file and one format per kernel.

The alternatives considered:

| Format | Why not |
|---|---|
| TOML plus a separate Python oracle | Two files to keep in step for no gain. TOML on its own cannot hold the oracle beyond a one-line expression. |
| JSON | No comments, and the same two-file problem. |
| YAML | Needs an extra dependency, has well-known parsing surprises, and the same two-file problem. |

The cost of Python is that a spec is executable code, not inert data. That is acceptable here because specs are written or reviewed by a person and locked against agent edits (see [Keeping the agent honest](#keeping-the-agent-honest)).

## Stage 1: lint

Cheap static checks on the assembly source and on the object it assembles to, made before anything is executed. A kernel fails if it:

- calls any external function, or makes a system call
- declares writable data
- uses a register the platform reserves (`x18` on Apple platforms)
- exports any symbol other than the kernel itself
- lowers its stack pointer more than a page (4,096 bytes) below the lowest stack address it has touched, touches the stack more than a page below it, lowers the stack pointer by an amount held in a register, or sets it in a way that cannot be followed

A kernel is a pure function over the buffers it is given. These rules keep it that way.

### The stack rule

The last rule keeps a kernel's frame from stepping over the guard page at the end of a thread's stack, where its first store could land in other memory without a fault. A frame larger than a page is lowered a page at a time, with a load or store into each page before the next; a frame whose size is known only at run time is rounded up to whole pages first. The judge cannot find this by running the kernel, since it calls kernels on a thread with plenty of stack, so it disassembles the object and follows the stack pointer along every path from the kernel's entry (`judge/stack.py`). The caller's stack pointer counts as touched; an indirect branch is taken to reach every instruction. A break is reported with its offset from the kernel's symbol and the instruction as objdump prints it. Why the rule exists, why 4,096 bytes on both architectures, what it does not see, and how a kernel keeps it: [stack-probe-design.md](stack-probe-design.md).

A kernel that ships as C is held to the same rule, though not to the other rules of the lint: its compiled code calls `memset` and the like. The judge has the compiler print the C's assembly listing with the judge's flags (`-S`, and `-masm=intel` on x86-64) and follows the stack pointer through that. In the listing an indirect branch reaches only the code labels whose address the code takes, which are a jump table's targets, and a call to `___chkstk_darwin`, Apple's probe, is counted as touching every page of the size it is given in `x9`. A break fails `check` as `lint`, named by its line in the listing. Why the listing and not the object, and what a call does to the rule: [stack-probe-design.md](stack-probe-design.md#the-rule-on-compiled-c).

A change that a lint rule requires is kept when `check` passes and `compare --against HEAD` does not find it significantly slower; it need not be faster. `compare` times against a version at `HEAD` that fails a newer rule, and says so, rather than refusing.

The rules are the same everywhere. What counts as a call, a system call or a reserved register is listed under [Per architecture](#per-architecture).

## Stage 2: correctness

The kernel and `naive.c` are both run against the oracle. Checking `naive.c` as well matters: if it is wrong, the speed comparison is meaningless.

### Inputs

Every case is generated from a fixed seed, so a failure can always be reproduced.

- **Sizes.** Every size from `min_n` to 65, then each power of two up to about four million, together with one less and one more, and five sizes far from any power of two, from 200,003 to 3,000,001. Small sizes catch mistakes in leftover-element handling; the neighbours of powers of two catch mistakes at block boundaries; the others give a large path leftovers and a search depth that no power gives. Above 65,536 elements fewer value classes are tried at each size (see [Above 65,536 elements](#above-65536-elements)).
- **Values.** Chosen per data type:
  - random data
  - all elements equal
  - sorted ascending and descending
  - floating point: NaN (including quiet NaNs with a payload, negative NaNs and signalling NaNs by default unless opted out; see [NaNs of several bit patterns](#nans-of-several-bit-patterns)), both infinities, both signed zeros, denormals, and whole numbers whose every sum is exact (see [Exact data for a tolerance](#exact-data-for-a-tolerance))
  - for an argument with `edges`: values on and next to the values where the scalars change the answer (see [Values at the scalars' edges](#values-at-the-scalars-edges))
  - booleans: also `dirty_some`, `dirty_all` and `dirty_at`, placing bytes from 2 to 255 (including 2, 128, 255 and a drawn byte per case) among 0 and 1
  - integers: the minimum and maximum values
- **Aliasing.** When an `Out` declares `alias="x"` and is active on the architecture (`on` is omitted or includes it), each size and scalar set also runs a thin sweep (and half of fresh cases) with `out` pointing at the same writable buffer as `x` (`alias=true`).
- **Positions.** For sizes up to 65, the interesting element (the maximum, a NaN, a single negative zero, the only `True` in a mask) is placed at every possible index in turn. This catches a kernel that is right except in one lane of one vector. At larger sizes it is placed at the start, the middle and the end, which is what reaches code that only runs once a kernel is well into an array: `clip` with a zero lower bound redoes a chunk when it meets a negative zero among ordinary values, and nothing but a single one far into the array gets it there.
- **Ties.** Duplicates of the winning value at several positions, since NumPy defines which one wins. For a search, needles equal to elements of the array, drawn from it at every size (see [Values drawn from another argument](#values-drawn-from-another-argument)).
- **Alignment.** Each case runs with the buffers at several different offsets from an aligned address, one of them an odd byte, where no element is aligned to its size (see [Buffers at an odd byte](#buffers-at-an-odd-byte)).
- **Outside the domain.** An input that callers can send outside what `prepare` makes of it, such as an unsorted array to a search, is also tried without `prepare`, for memory safety and the calling convention only (see [Inputs outside the domain](#inputs-outside-the-domain)).
- **Fresh random cases.** After the fixed cases, a batch generated from a new seed on every run. The seed is printed. This stops a kernel from passing by fitting the fixed cases.

### Memory safety

Buffers are not ordinary allocations. The judge maps them so that:

- **Reads and writes past the end crash.** Each buffer ends exactly at the boundary of an inaccessible page, and a second arrangement starts it exactly after one. Any access outside the buffer, by even one byte, faults.
- **Writes to inputs crash.** Input buffers are mapped read-only for the duration of the call.
- **Writes past the used output are detected.** The unused part of an output buffer is filled with a known pattern and checked afterwards. A spec can relax this for one buffer; see [Scratch output](#scratch-output-writing-inside-the-capacity).

The rule is strict: a kernel may not read outside its buffers at all.

#### Buffers at an odd byte

*Decided for [issue 383](https://github.com/sofeikov/hotkernels/issues/383).*

A kernel takes any address. NumPy allows an array whose elements are not aligned to their size: a view at an odd byte offset of another array, `np.frombuffer(data, dtype, offset=1)`, a field of a packed structured type. Most hooks hand such an array to a kernel as it is, since the kernels read any address ([delivery-design.md](delivery-design.md#testing-the-binding)). Until this arrangement the judge never placed a buffer so: `end` and `start` put it at a page boundary less a whole number of elements, and `mid1` to `mid3` a whole number of elements past a 64-byte boundary. So no kernel's contract covered such an array, and the sanitizer run of `delivery check` found seven kernels that ship as C reading one through a `const double *` or the like, which C leaves undefined.

**The arrangement.** In `odd` a buffer ends one byte before the guard page after it. The page boundary is even and a buffer of 2-, 4- or 8-byte elements has an even length, so it starts at an odd address and none of its elements is aligned to its size. Every buffer of the case, inputs and output, is placed so. A buffer of one-byte elements is aligned at any address, and `odd` is one more placement for it.

**Where it is tried.** Up to 65 elements, as every other arrangement: each plain value class runs in all six, and the positional ones rotate through them index by index. Above, where the full sweep runs each case flush against each guard page alone, each size gets one more case in every scalar set: every input random, every buffer at an odd byte. A value class chooses values and a size chooses a path; the address matters to the path, and random data reaches the path a size takes. The thinner sweeps, the cases above a spec's size cap and the fresh cases take it as well; the pairings of two inputs' classes and the cases without `prepare` alternate between `end` and `start` alone. The fixed cases of `nanmean_all_f64`, one input, grow from 20,448 to 21,281, of which 3,374 are at an odd byte.

**What it catches.** A kernel that relies on its elements being aligned. One that finds an element from a rounded address, one whose head loop steps whole elements to a vector boundary that an odd address never reaches, a load or store that requires alignment: on x86-64 `movaps`, `vmovaps` and `vmovdqa`, which fault at any other address; on ARM64 the exclusive and acquire-release loads and stores, which fault at any address not aligned to their size, while the ordinary loads and stores, scalar and vector, take any address in ordinary memory. A fault is a crash with `SIGSEGV` or `SIGBUS`, reported as memory safety; a misframed element is a wrong result. The selftest's `argmax_f32` variant `element_aligned` rebuilds its pointer from the 16-byte boundary below it and a whole number of elements, which is right at every address the other arrangements give and wrong at an odd one.

**What it does not.** The byte left before the guard page means a read of exactly one byte past the end does not fault at `odd`; `end`, where the same kernel's leftovers are the same, catches it. A read before the start faults only in `start`, where the buffer begins at the guard page. At `odd` it begins well after the page before it, so a kernel that rounds an odd address down and reads from there is caught by the elements it then uses being wrong, not by a fault.

**What it found.** On the Apple M1 Pro all 72 kernels under `kernels/` pass with it, assembly and C: nothing on ARM64 relied on its elements being aligned. The x86-64 kernels have not been run at an odd byte yet.

**Why every kernel and not a spec's choice.** The binding passes such arrays to most kernels, so a kernel that cannot take one is a kernel whose hook has to decline them, and that is better known from the judge than from a user. A spec that needs aligned buffers would have to say so, and its hook would have to test for it; none does today.

**C at an odd byte.** C leaves a load or a store through a pointer not aligned to its type undefined, whatever the processor does with it. The seven `naive.c` the sanitizer found, which ship as the kernel on ARM64 and two of them on x86-64 as well, now read and write their arrays through a type aligned to one byte (`typedef double any_f64 __attribute__((aligned(1)))`), as the binding's own loops do. The machine code clang makes of them with the judge's flags, for this Apple M1 Pro, for the `apple-m1` of the wheels and for x86-64-v3, is the same instruction for instruction, so nothing is timed again. The sanitizer run of `delivery check` suppresses nothing now, and it runs every kernel that ships as C on the arrays the binding hands it, so it is what finds the next such read. A `naive.c` that is only a reference keeps its plain pointers: clang makes loads of them that take any address on both architectures.

#### What the strict rule costs

A SIMD kernel handles several elements per step, say four. An array of 37 elements is nine full steps plus one element left over. There are two ways to deal with the leftover:

- **Stay inside the buffer.** Handle the last element with separate, slower code. This is extra code and extra branches.
- **Read past the end.** Load one more full step of four, and ignore the three values that are not part of the array. This is shorter and faster, because every step looks the same.

Reading past the end changes nothing, so it is harmless as long as the extra bytes belong to the program. Memory is handed out in fixed-size pages. If the array happens to end at the very edge of the last page the program owns, the extra read lands on memory it does not own and the program crashes. Code that uses this trick therefore has to check how close it is to a page edge first.

The trick only matters for tiny arrays, where the leftover is most of the work. For an array of a million elements the leftover is a rounding error. The rule stays strict because it is simple to state to an agent and simple to verify. It can be relaxed for specific kernels later if the survey shows that tiny arrays are where the wins are.

Some architectures offer a third way: a masked load, which names the elements it wants and does not touch the others, so nothing outside the buffer is read and nothing faults. x86-64 has one and ARM64 NEON does not. Whether it satisfies the rule is [open issue 3](x86-64-design.md#open-issues) of the x86-64 design.

#### Scratch output: writing inside the capacity

*Decided in review of the survey.*

By default a kernel may write only the output it reports. A spec can relax this for one output buffer by declaring it as scratch:

```python
Out("out", "f32", capacity="n", used="return", scratch=True)
```

A kernel may then write anywhere inside the declared capacity of that buffer. Only the reported part is compared with NumPy; the rest holds unspecified values. Writing even one byte past the capacity is still a failure, as is every other memory rule.

**Why it is needed.** Mask selection (`a[mask]`) copies the selected elements to the output. The simple loop asks "is this element selected?" before each store, and on an unpredictable mask the processor guesses that answer wrong about half the time. The fast loop does not ask: it stores every element at the current output position, and moves the position forward only if the element was selected. An unselected element is overwritten by the next one. The survey measured this on ARM64 at 0.34 ns per element against 3.2 ns for the loop that asks. A vector kernel does the same with a whole block of elements per store.

**The last-element problem.** Overwriting only works while there is a next element. Whatever was stored last and not selected stays where it is, just past the reported output. With the scalar loop that is at most one stray element; with a vector kernel it is up to one block minus one. The reported count and the reported elements are correct. The slots after them are not empty, and not what they held before the call.

That has consequences, which is why scratch is opt-in per buffer and not the default:

| Consequence | What it means in practice |
|---|---|
| The tail of the buffer is garbage | The binding must hand the user exactly the reported elements and never a view of the whole buffer. Otherwise values the mask excluded become visible |
| The buffer must be big enough for the stray writes | A block store at output position `k` is safe only because `k` never runs ahead of the input position, so a capacity of `n` always suffices. A binding that counts the selected elements first and allocates exactly that many cannot give a scratch kernel the whole input on that buffer: the last block would run past the end. It can give it a piece of the input at a time, each no longer than the room left in the buffer, which is what the binding does for `x[mask]` and `np.nonzero` ([delivery-design.md](delivery-design.md#selection-into-the-result)) |
| Capacity `n` costs memory | NumPy counts first and allocates only what is selected. Allocating `n` for a mask that selects 1% touches a hundred times more memory before the result is shrunk. The binding has to choose between that and a count pass followed by a strict tail, or pieces that fit the room left |
| A caller's own buffer cannot be scratch | With `np.compress(mask, a, out=buf)` the buffer belongs to the user. Stray writes past the result would change data the user can see. The binding must use a strict kernel, or a temporary buffer, whenever the output is not its own |
| The judge checks less | For a scratch buffer the judge no longer detects a kernel that stores one element too many inside the capacity. A wrong count or a wrong reported element is still caught by the comparison, and a store past the capacity is still caught by the guard page |
| Two correct kernels can differ | The tail is unspecified, so byte-for-byte comparison covers the reported part only |

**Working memory.** A capacity can be a multiple of `n`, `capacity=Times(3)`, and a kernel that needs memory in proportion to its input uses a scratch output for it: the stable `argsort` kernels report `n` indices at the start of a buffer of `3n` and keep the elements they are moving in the rest ([sort-design.md](sort-design.md#the-judge)). The judge supports one output per kernel, and this needed nothing else of it. Every consequence in the table holds, the first most of all: the buffer is the binding's own, and the user is handed a copy of the reported part.

The assembly still needs care at the end of the input: the leftover elements that do not fill a block are handled one at a time, because a full block load would read past the input, which stays forbidden.

### Calling convention

Assembly can corrupt its caller in ways that tests pass by luck. The judge calls each kernel through a small assembly wrapper that fills every register the kernel is required to preserve with known values, calls the kernel, and verifies they are unchanged, along with the stack pointer. There is one such wrapper per architecture. What each one checks is listed under [Per architecture](#per-architecture).

### Comparison

- **Exact mode:** the output bytes must equal the oracle's bytes.
- **Tolerance mode:** each value must be within the declared number of units in the last place. NaN and infinity must appear in exactly the same positions.
- **Tolerance with a scale:** by default the unit in the last place is taken at the size of the value itself. That is wrong for a running sum: terms that cancel leave a small result carrying the rounding error of the large terms, and a reordered float `cumsum` then differs from NumPy's by millions of units of the result while being exactly as accurate. A spec can therefore supply a scale function with its tolerance, `mode={"tolerance_ulp": 4, "scale": fn}`, which returns per output element the magnitude the unit is taken at. For `cumsum` that is `(i + 1) * (|x[0]| + ... + |x[i]|)`, the standard bound on the error of adding in any order. The price is a weaker check where the bound is wide: for float32 from about 16,384 elements of random data it no longer notices a single skipped element. What closes that is the next item.
- **Exact on exact data:** a tolerance spec can name value classes on which it is compared exactly all the same, `mode={"tolerance_ulp": 4, "scale": fn, "exact_on": ["exact_sum"]}`. See [Exact data for a tolerance](#exact-data-for-a-tolerance).
- The return value is compared the same way as output buffers. A float return is read from the register's bits, never through a Python float, which would quiet a signalling NaN.
- A NaN in a failure message is followed by its bits, `nan (0x7ff8000000000000)`: NaNs that differ in sign, payload or quietness all print as `nan`.

### NaNs of several bit patterns

Every NaN the general classes make is `np.nan`, positive and quiet with no payload. Every floating-point `In` and `InOut` also gets two classes per pattern in `NAN_PATTERNS` by default, unless the spec opts out with `nan_patterns=()` or a subset:

| Pattern | Bits | Classes |
|---|---|---|
| `payload` | positive, quiet, a nonzero payload drawn per case | `nan_payload_some`, `nan_payload_at` |
| `negative` | `-np.nan`: sign set, quiet, no payload | `nan_negative_some`, `nan_negative_at` |
| `signalling` | positive, quiet bit clear, a nonzero payload drawn per case | `nan_signalling_some`, `nan_signalling_at` |

- **One pattern to an array.** Each array holds NaNs of a single bit pattern, drawn once per case.
- **On by default, opt-out only for issue 272.** Under [decline-design.md](decline-design.md), a spec's domain is everything NumPy can pass. A spec opts out of a pattern only where NumPy itself has no single answer ([issue 272](https://github.com/sofeikov/hotkernels/issues/272)). The comparison stays byte for byte.
- **Left out of `classes()`.** `classes()`, from which `delivery check` and `timed_classes` read general classes, leaves both the NaN pattern classes and the dirty boolean classes out; `arg_classes()` adds them per argument.

The original design of the classes is [nan-patterns-design.md](nan-patterns-design.md), and their move to the default domain is in [decline-design.md](decline-design.md).

### Kernels that decline

A spec may declare `Kernel(declines=Declines(when=fn, why=text))`, where `when` takes the oracle's arguments and returns whether the kernel is permitted to decline the call ([decline-design.md](decline-design.md)).

- **Return convention.** A declining kernel returns `usize` (`SIZE_MAX` to decline) or `i64` (`-1` to decline) — all ones in the integer result register. The force-included `kernel.h` defines `HK_KERNEL_DECLINED` to that sentinel for `naive.c`. A kernel that would otherwise return `void`, `f32` or `f64` returns `usize` (`0` on success, `SIZE_MAX` to decline), with a float result written to a one-element `Out("result", dtype, capacity=1)`.
- **Permissive check.** Where `when` is true, both a decline and NumPy's result pass. Where `when` is false, a decline fails as `wrong result` (`declined an input its spec does not let it decline`). On a decline, output contents are not compared, while guard pages, read-only inputs and preserved registers are still checked.
- **No decline when mutating caller memory.** `Kernel` refuses `declines` beside an `InOut` argument or an `Out` with `alias`.

### Aliased outputs

An output buffer may declare `Out("out", dtype, alias="x")` (and optionally `on=("x86_64",)` to limit the capability to specific architectures). On an architecture where `alias` is active, the judge also runs cases with `alias=true` in which both `x` and `out` receive the same writable guarded buffer seeded with `x`'s input bytes. On other architectures `out` is checked as an ordinary non-aliasing output.

### Exact data for a tolerance

The tolerance of a running sum is as wide as the reordering it allows, and that grows with the position and the size of the terms. Fuzzing the kernels outside the judge showed how wide it gets for float32 ([issue 11](https://github.com/sofeikov/kernel-arena/issues/11)):

| Elements | Allowed error at the last element | True value there | Passes with one element dropped from the sum |
|---|---|---|---|
| 1,024 | 0.25 | 7.3 | no |
| 4,096 | 4 | 57.7 | no |
| 16,384 | 64 | 22.2 | yes |
| 1,048,576 | 262,144 | 761 | yes |

An output frozen at the midpoint passed from 100,000 elements. Float64 rejects these at every size. The tolerance cannot be narrowed without rejecting correct kernels: the bound is what adding in another order can cost.

The way out is data on which order costs nothing. A float type holds every whole number up to 2<sup>digits</sup> exactly, 2<sup>24</sup> for float32 and 2<sup>53</sup> for float64. If the elements are whole numbers whose magnitudes add up to no more than that, every sum of any of them, grouped and ordered in any way, is a whole number in that range, and every addition on the way is exact. Any order then gives the true sum, which is NumPy's to the bit.

- **The `exact_sum` class** is that data, for every float argument: nonzero whole numbers of random sign, of magnitude at most 1,000 or 2<sup>digits</sup> / n, whichever is smaller. At four million elements float32 gets magnitudes up to 3. No element is zero, so leaving any one out changes the sum. A selftest step confirms the promise at every size the judge checks.
- **A tolerance spec names the classes it is exact on**, `"exact_on": ["exact_sum"]` in its mode. A case is compared byte for byte when every floating-point input has one of them; in any other case the tolerance applies. A name that is not a value class of a floating-point input is refused when the cases are made.
- **These classes are tried at every size.** Above 65,536 elements the sweep keeps few classes per argument, `random` and one more in turn, since large arrays are slow to build; a class in `exact_on` is kept there at every size, in every scalar set. Those sizes are where the tolerance is widest.
- **The spec declares it, not the judge.** Exactness on whole numbers is a property of the arithmetic: a sum has it, a mean (a division) or a product of many terms does not. The spec says what its kernel computes.

`cumsum_f32` and `cumsum_f64` declare it. They are the only kernels with a tolerance. The class is a general one and so is tried on every float kernel, which costs each of them one more class at sizes up to 65,537, as any new class does, and gives the exact kernels whole-number data beyond the four values of `ties`.

A fixture, `running_sum_f32`, has `cumsum_f32`'s spec and a broken variant that leaves the element at index n / 2 + 1 out of the sum above 65,536 elements. Without the exact cases it passes all 20,908 cases of the judge; with them it fails at the first size it is wrong at, `n=65537 arr=end seed=1 x=exact_sum`.

What it does not give: a check of the rounding itself on data that rounds. The tolerance still decides on every other class, and a kernel that is a few units further from NumPy than it should be on random data, but exact on whole numbers, passes as before. The point is that a kernel which computes the wrong sum is caught at every size.

### Crashes

Each kernel is checked in a separate process. If it crashes, the judge reports which case was running and fails the kernel; the judge itself keeps going.

### Failure output

Output is written for an agent to act on: short, and specific enough to reproduce. Only the first failure is shown.

```
FAIL argmax_f32 (arm64): wrong result
  case:     nan_at_index  n=37  nan_index=33  offset=4  seed=1234
  expected: 33
  got:      0
  rerun:    uv run judge check argmax_f32 --case nan_at_index:37:33:4:1234
```

## Stage 3: speed

Timing is best effort for now. The method below is careful enough to trust a clear result, and it gets stricter if the project starts finding results worth defending.

### What is timed

| Contender | How it is timed |
|---|---|
| The assembly kernel | Inside C, called in a loop through a function pointer |
| `naive.c` | The same loop; compiled by the judge with `clang -O3`, tuned for the machine it runs on (`-mcpu=native` on ARM64, `-march=native` on x86-64) |
| NumPy | The oracle function, called from Python |

The kernel directory cannot change compiler flags, so the C baseline cannot be weakened.

The NumPy number includes NumPy's own per-call overhead, because that is what a user experiences. The assembly number does not yet include the cost of our binding, which does not exist until phase 3. So at small sizes the comparison with NumPy flatters the kernel, and the comparison with naive C is the honest one. The report says this next to the NumPy column. Phase 3 measures end to end.

### Sizes

A fixed sweep: 16, 64, 256, 1,024, 4,096, 16,384, 65,536, 262,144, 1,048,576, 4,194,304 and 16,777,216 elements. This spans data that fits in the fastest cache through to data far larger than any cache.

### Method

- **Repeat count.** For each size the loop count is calibrated so one sample takes at least 1 ms.
- **Samples.** 300 samples per contender per size. Where a single call of some contender lasts longer than 1 ms, fewer fit the same time, and never fewer than 30; every contender at that size gets the same number. Why the samples are short and many is under [Short samples](#short-samples).
- **Interleaving.** Samples from the contenders are alternated, so slow drift in the machine affects all of them equally.
- **Varied inputs.** At small sizes the loop cycles through a pool of different inputs. Timing one input repeatedly lets the processor memorise its branch pattern, which makes branchy code look faster than it is on real data.
- **NumPy's pool.** A spec whose NumPy routine branches on the data has NumPy timed on a pool of fresh inputs of its own: see [NumPy's pool](#numpys-pool).
- **Input shapes.** Where speed depends on the data (how many mask elements are true, where the maximum sits), the spec lists a few named distributions and each is timed.
- **Performance cores.** The timing thread is kept on a performance core. On macOS it asks for the highest scheduling priority class, which does that.
- **Where the output sits.** The judge decides where each output buffer of a timed call lies relative to that call's inputs, and does not leave it to the allocator. See [Where the output buffer sits](#where-the-output-buffer-sits).

### NumPy's pool

*Added for [issue 473](https://github.com/sofeikov/hotkernels/issues/473). The design and its measurements are in [numpy-pool-design.md](numpy-pool-design.md).*

The pool above holds as many inputs as keep 4,096 elements in all, at most 64: one input from 4,096 elements up. That keeps the kernel's data in the fastest cache, but a NumPy routine that branches on its data, called over and over on so few inputs, has its branches learned, and NumPy looks faster than on data it has not seen: on the Apple M1 Pro up to 3.8x for `np.searchsorted` with 64 needles, 2.5x for `x[mask] = value` and 1.3x for the stable `argsort`, at 16,384 elements and below.

- **The spec says so,** with `numpy_branches=True`, and the judge then times its NumPy column on a pool of its own: as many inputs as fit in 8 MB, counting every input array of a call, at most 1,024, never fewer than the kernel's pool, and beginning with it. The rest come from the next seeds, built as the kernel's are.
- **Only NumPy's column changes.** The kernel and the naive C keep the small pool; `compare` and the table of the close placement time no NumPy.
- **8 MB, not more,** because the kernel's data stays in the fastest cache and NumPy's should not move further from it than it must. On copies of the kernel's pool, its branches at a larger pool's footprint, NumPy took 0.92 to 1.20 times its time on the pool itself up to 8 MB, either way and with no trend in the size; from 32 MB a binary search took 1.36 to 1.51 times as long at every size, for the cache alone.
- **The report says so** under the table, and the JSON report gives NumPy's pool by table and size (`numpy_pool`).
- **What it leaves.** A search of few needles into a large array: with 15 needles the predictor still learns the 16 inputs of 8 MB at 65,536 elements. x86-64 was not measured; the flag is on the spec, shared by both architectures.

### What is reported

There are no pass or fail thresholds on speed. For each size, and overall, the judge reports:

- the median time of each contender
- the speedup of the kernel over naive C and over NumPy
- **a 95% confidence interval for each speedup**, computed across fresh-process rounds (Student's t on the log speedups) by default, or by paired bootstrap resampling when `--rounds 1` is passed
- **whether the speedup is statistically significant**, meaning the interval does not include 1.0
- **the machine's one-minute load average** at the start and end of the sweep, printed in the table header and saved in the JSON report (`load_average`, `load_average_end`)

The overall figure is the geometric mean of the per-size speedups, with its own interval.

```
argmax_f32 (arm64, Apple M1 Pro)        vs naive C              vs NumPy (includes call overhead)
        n      kernel      speedup   95% interval          speedup   95% interval
       16      3.1 ns       1.02x    0.97 – 1.06  n.s.      310x     ...
    4,096      210 ns       2.41x    2.36 – 2.47             3.9x    ...
  ...
  overall                   2.10x    2.05 – 2.16             ...
```

### Short samples

*Changed after the first x86-64 kernel. The method used to be 30 samples of 10 ms.*

**What went wrong.** On the x86-64 machine, with a desktop session running, `compare` was given the same kernel as both contenders, seven times. Three of the seven verdicts were "significant" (0.975x, 1.011x, 0.994x). Every size up to 1,048,576 bytes read 1.00x each time. The two largest, 4,194,304 and 16,777,216, differed by up to 17% between two copies of the same code.

**Why.** Those two sizes do not fit the 2 MB cache a core has to itself. They are served from the cache and the memory that all cores share, so the memory traffic of the other cores slows them, and on a desktop that traffic comes in bursts a few milliseconds long, many times a second. Single calls show it: at 4,194,304 bytes one call took 39.5 to 40.0 us nine times out of ten, while samples of 249 calls in a row averaged anything from 39.8 to 68 us. A 10 ms sample nearly always contains part of a burst, so its time is a mixture, and the median of 30 mixtures moves with how much each one caught.

**What changed.** The same measuring time, cut finer: 300 samples of 1 ms. A 1 ms sample is either clear of the bursts or inside one. Most are clear, and the median is then the undisturbed time. One function timed against itself twenty times over, largest difference between the two medians:

| Size | 30 samples of 10 ms | 100 samples of 3 ms | 300 samples of 1 ms |
|---|---|---|---|
| 4,096 | 0.11% | 0.03% | 0.03% |
| 65,536 | 0.45% | 0.04% | 0.03% |
| 1,048,576 | 1.02% | 0.14% | 0.14% |
| 4,194,304 | 16.3% | 0.68% | 0.10% |
| 16,777,216 | 16.5% | 1.27% | 0.32% |

- **The statistics are unchanged:** medians, the paired bootstrap, the geometric mean. Only the samples they are computed from are shorter and more numerous.
- **A run takes as long as before.** The time given to a size is what 300 samples of 1 ms take per contender. If one call of a contender is longer than 1 ms, fewer samples are taken of every contender at that size, down to 30.
- **Results recorded before the change** were taken with 30 samples of 10 ms. On the Apple M1 Pro they were taken with nothing else running; whether that machine shows the same effect has not been measured.

### Where the output buffer sits

*Added when the survey was run on x86-64.*

**What goes wrong.** An x86-64 processor decides whether a load has to wait for an earlier store by comparing only the address bits within a 4 KB memory page. If the output buffer starts a few bytes after the input, counted within the page, each store looks like a store to the elements about to be loaded, and the loop stalls. The naive C running sum over 1,048,576 `int64` then takes 1.46 ms instead of 0.29 ms. The slowdown is largest 8 to 32 bytes after the input, visible at 128 and gone at 256.

**Why the judge has to care.** It used to take its timing buffers from NumPy's allocator. Two arrays of a power-of-two size made one after the other often sit exactly 16 bytes apart within the page, because the allocator puts a 16-byte header before each. Which sizes of a sweep landed there changed from one process to the next. A `compare` could then be decided by the allocator.

**What the judge does.**

- **Every timing is taken with the output clear of the inputs.** Each output buffer starts either exactly where each input of its call does, counted within the page, or at least 256 bytes after it. This is what `run`, `bench`, `compare` and the selftest time.
- **`run` and `bench` add one table that times the bad case on purpose:** the output 16 bytes behind its input. A caller's arrays are often there, so a kernel that stalls in that position is slower for real users than its main table says. The table has the kernel in the close placement, the same code with the output clear (`apart`), and naive C in the close placement. A speedup below 1 against `apart` is what the placement costs.
- **The two placements differ in nothing else.** In both, the output starts at the same position within a 64-byte cache line as it would 16 bytes after the input. Without that, the two would also differ in how many vector stores straddle two lines, which alone moved times by up to 17%.
- **The input an output is placed against** is the first one with as many elements as the output, since that is the one a kernel reads in step with its writes; otherwise the first input.
- **Only `Out` buffers are placed.** An in-place buffer is its own input.
- **The outputs of a pool of small inputs are carved from one block**, each as low as its rule allows, so they stay as close together as the inputs are.

```
cumsum_i64: output buffer 16 bytes behind its input, counted within a memory page

           n     naive C      apart*  speedup  [95% interval]
       4,096    783.1 ns    782.8 ns    1.00x  [1.00 – 1.00] n.s.
      65,536     12.5 us     12.5 us    1.00x  [1.00 – 1.00] n.s.
     262,144    449.4 us     65.6 us    0.15x  [0.14 – 0.15]
   1,048,576     1.46 ms    294.1 us    0.20x  [0.20 – 0.20]
   4,194,304     2.57 ms     2.61 ms    1.02x  [1.01 – 1.03]
```

That is `cumsum_i64` as plain C on the Intel Core i5-14600KF. The cost shows where the data lies in the third-level cache, and not where it fits the second-level cache or is larger than all of them.

**Limits.**

- **The close table covers one distribution and the default scalars**, and starts at the first size that is timed on a single input. The outputs of a pool of small inputs cannot each be 16 bytes behind their own input and stay close to one another, and spreading them over many pages would be timed instead.
- **The close table is not part of the overall figure** and plays no part in `compare`. Whether a kernel has to do well in it is for a person to decide.
- **NumPy is not in it, and its column in the main table is not placed.** The oracle allocates its own result, so the allocator still decides where that lies. A NumPy time can be several times higher at one size than at its neighbours for this reason. `uv run delivery time` measures real calls and is the place to compare with NumPy.
- **The same rule runs on ARM64.** It costs nothing where the processor compares whole addresses, and the close table then reads 1.00x. That has not been measured yet.

### Noise

Before and after the sweep the judge times a small fixed reference loop and reads the machine's one-minute load average. The start and end load averages are printed in the timing table header (`load 0.85 -> 0.92`) and saved in the report's `environment` (`load_average`, `load_average_end`). If the canary drifts by more than 3%, the platform says the machine is throttled (Low Power Mode on macOS, or turbo off / power-saving governor on Linux), or the peak one-minute load average reaches `2.0` (on either macOS or Linux), the report carries a prominent warning that the machine was noisy. The numbers are still shown; the reader decides whether to rerun (or take more `--rounds`).

### Comparing two versions of a kernel

During iteration the question is narrower: is this edit enough faster than what we had to earn its code? `judge compare` builds the kernel from an earlier git revision alongside the working copy and times the two interleaved. It reports one of four outcomes:

- `significantly faster` — 95% interval above 1.0 and overall speedup at least `1.02x` (`COMPARE_MIN_GAIN`)
- `faster, below keep margin` — 95% interval above 1.0, but overall speedup below `1.02x`
- `no significant difference` — 95% interval includes 1.0
- `significantly slower` — 95% interval below 1.0 (any significant regression, with no margin)

An agent in a `/goal` run keeps an edit only when `compare` says `significantly faster`. This is bookkeeping for the iteration loop, not a decision about shipping. Whether the finished kernel is worth shipping stays with a person (see principle 4 of [core-design.md](core-design.md#principles)).

**Rounds.** *Added for `compare` after the first x86-64 kernel, and extended to `run` and `bench` for [issue 12](https://github.com/sofeikov/hotkernels/issues/12) and [issue 51](https://github.com/sofeikov/hotkernels/issues/51).* `compare` takes five rounds (`COMPARE_ROUNDS = 5`), and `run` and `bench` take three rounds by default (`RUN_ROUNDS = 3`, configurable with `--rounds 1`..`10`), each in a process of its own, splitting both the sample limit and the slow-size minimum (`MIN_SAMPLES`) across the rounds.

- **Why.** Two builds of the same source are not the same inside one process. They are loaded at different addresses, and that alone can cost one of them a mispredicted branch per call at one size. Every sample of that process carries the same offset, so a within-process bootstrap interval does not contain it, and with [short samples](#short-samples) that interval is only a few tenths of a percent wide — tight enough that quiet re-runs fell outside it ([issue 12](https://github.com/sofeikov/hotkernels/issues/12)). On the x86-64 machine, 41 comparisons of a kernel with itself were off by up to 0.7% overall and by up to 4% at a single size, and most of them were called significant.
- **What a round changes.** A new process loads every library somewhere else and draws the placement and run-to-run variation again. The spread between rounds is therefore the uncertainty that matters.
- **The statistics.** Within a round a speedup is the ratio of the two median times, as everywhere else. Across rounds it is the geometric mean of those ratios, and its 95% interval comes from how much the rounds differ (Student's t on the logarithms, `rounds - 1` degrees of freedom). The overall figure is treated the same way: one geometric mean over the sizes per round, then the interval across rounds.
- **Keep margin (`COMPARE_MIN_GAIN = 1.02`).** *Added for [issue 277](https://github.com/sofeikov/hotkernels/issues/277).* Forty five-round self-comparisons of four kernels (`argmax_f32`, `compress_f32`, `cumsum_i64`, `clip_f64`, five repeats each on both architectures) measured the empirical noise floor of the five-round method:

| Machine | Load average | Self-comparisons | Called significant | Overall range | Worst single-size |
|---|---|---|---|---|---|
| Apple M1 Pro (ARM64) | 7.1 – 35.2 | 20 (4 × 5) | 0 / 20 | `0.9982x – 1.0021x` (max 0.21%) | `0.9700x – 1.0288x` (3.0%) |
| Intel Core i5-14600KF (x86-64) | 0.61 – 1.28 | 20 (4 × 5) | 0 / 20 | `0.9953x – 1.0062x` (max 0.62%) | `0.9453x – 1.0746x` (7.5%) |

  With five rounds, zero of forty self-comparisons were falsely called significant, and the largest overall point-estimate drift was 0.62%. Requiring at least **1.02x (2% overall)** sits roughly three times above the worst x86-64 self-comparison drift and filters out sub-2% micro-edits (38% of historical kept attempts in [issue 277](https://github.com/sofeikov/hotkernels/issues/277)) that add assembly complexity without user-visible gain.
- **What it costs.** The same measuring time (since both maximum and minimum samples are split across rounds), plus `rounds` process starts.
- **Single-process and multi-round overrides.** Passing `--rounds 1` to `run` or `bench` runs in one process with the paired bootstrap interval as before; passing up to `--rounds 10` lets the judge pool up to ten fresh processes itself (for example on a noisy machine, [issue 51](https://github.com/sofeikov/hotkernels/issues/51)) instead of wrapping it in a shell loop.

## Results

- Every `judge run` writes its full report as JSON under `.judge/`, which is not committed.
- `judge run --record` also copies the report into `results/`, one file per kernel, architecture and machine. Recording is a deliberate step taken when a person decides the result is worth keeping. Recorded results are committed for now; this can be revisited.
- A recorded result holds the timings and intervals per size, the round count (`rounds`), the processor model, the operating system, compiler and NumPy versions, the start and end load averages (`load_average`, `load_average_end`), and the git revisions of the kernel, its spec and the judge.
- `judge leaderboard` turns the recorded results into `LEADERBOARD.md`: one row per kernel with its speedup over naive C and over NumPy.

The NumPy version is pinned in the lock file. Results are only comparable across the same NumPy version, since NumPy's own speed changes between releases.

## Keeping the agent honest

An agent told to make a number go up will sometimes do it the wrong way. The judge closes the obvious routes:

- **Limited write access.** During a kernel run, the only files allowed to change are that kernel's `<arch>/kernel.s` and the `attempts.md` beside it. The judge checks with git that the spec, `naive.c` and the judge itself match the main branch, and fails the run otherwise.
- **A human approves the reference.** `spec.py` and `naive.c` are reviewed by a person when a kernel is created, because everything else is measured against them.
- **Fixed compiler flags** for the baseline, as above.
- **Fresh random cases** on every correctness run, as above.

## Testing the judge

`judge selftest` runs the judge against fixture kernels that are wrong in known ways and confirms each one is caught for the right reason. This is the exit criterion for phase 1. The fixtures are checked at the same time, one thread each; a fixture's own checks run one after another, since each rebuilds its naive reference and harness into the same files. The two steps that build a fixture outside its thread, the timing buffers and the slow variant, run after the threads, so the slow variant is timed with nothing else running.

There are two fixture kernels, matching the two spec examples above: `argmax_f32` (returns a value) and `compress_f32` (writes variable-length output). Each has a correct, deliberately simple assembly version, plus broken variants:

A third fixture, `compress_scratch_f32`, covers [scratch output](#scratch-output-writing-inside-the-capacity). It is the same operation as `compress_f32` with the output declared `scratch=True`. Its correct kernel and its naive C both leave a stray element past the reported output, and must pass. The same assembly is a broken variant of `compress_f32`, where it must fail, so the two fixtures together prove the rule applies only where the spec asks for it.

A fourth, `tally_u8`, covers [scalar sets](#scalar-sets). It counts elements by their remainder modulo a scalar bucket count, which also sizes its output. Both of its broken variants are correct for the default bucket count and wrong for another, so they are caught only if the other sets are really run and the output is really sized by the scalar of the case.

`tally_u8` also covers [drawn scalar sets](#drawn-scalar-sets). Its spec lists 5, 16 and 24 buckets and draws a count from 1 to 1,024. A third broken variant clears at most 32 buckets, which is right for every listed count and wrong for any larger one, so it is caught only in a drawn set: the four sets of a run all stay at 32 or below about once in a million runs. Its selftest step also reruns the failing case with `--case` and requires the same failure, in the same words. Another step, which runs no kernel, confirms that the sets drawn from one seed come out the same from the spec loaded afresh, that another seed draws others, and that every drawn set has cases at every size of the thinner sweep, and at every large size of a probe spec with `large_checks`; and that the format refuses a `draw_scalars` that names an unknown scalar, draws a negative or fractional count, or is not a function.

A fifth, `rank_u8`, covers [a second length](#a-second-length). For each of a scalar number of needles it counts the elements of an array smaller than the needle. One broken variant reads a byte past the needles, which is caught only if that buffer is placed against the guard page by the scalar's value and not by `n`. The other handles the default number of needles whatever the scalar says.

`rank_u8` also covers [inputs outside the domain](#inputs-outside-the-domain). Its array is sorted, which makes the count a search, and declared `unprepared=True`. A third broken variant is right on every sorted array and reads up to fifteen bytes past the end of an unsorted one: it skips blocks of sixteen while a block's last element is below the needle, and relies on the first of the last sixteen elements to stop it, which only order guarantees. Without the unprepared cases it passes all 20,726 others. A selftest step confirms that the fixture has an unprepared case at every size and in every scalar set, and that from sixteen elements up its random array reaches the kernel out of order, and sorted without the field.

`rank_u8` also draws its needles from its array, and a selftest step confirms what [Values drawn from another argument](#values-drawn-from-another-argument) promises without running a kernel: at every size the fixture is checked at, in every scalar set, there is a case whose needles are all elements of the array as the kernel receives it, and the array holds repeated values. Above its cap that includes the sizes of its large cases.

`rank_u8` also covers [the size cap](#above-the-size-cap). Its full sweep stops at 1,025 elements, and it declares `large_checks=True`. A fourth broken variant counts one too many from 1,048,576 elements on. Without the large cases it passes all 21,024 others: the full sweep, the unprepared cases, which compare nothing, and the fresh cases, which stop at 5,000 elements. It is caught only if the large cases are really compared.

`compress_f32` also covers [NaNs of several bit patterns](#nans-of-several-bit-patterns). Two broken variants move elements through a floating-point register, each right on `np.nan` and every general class: `quiets_signalling` adds `-0.0`, which sets the quiet bit of a signalling NaN and changes nothing else, and `canonical_nan` writes every NaN as `np.nan`. Each must be caught on a case that names one of its classes, `quiets_signalling` on a signalling one. A step that runs no kernel builds every class at every size up to 65,536 and at the largest fresh size, for float32 and float64, and confirms that each NaN has its class's pattern, one pattern to an array, the positional NaN at its index alone; that float inputs get all three patterns by default while `nan_patterns=()` opts out; and that the format refuses an unknown pattern and the field on an integer input.

A seventh fixture, `compress_decline_f32`, covers [kernels that decline](#kernels-that-decline) and dirty boolean masks (`dirty_some`, `dirty_all`, `dirty_at`). Its correct version and `naive.c` decline with `HK_KERNEL_DECLINED` when any mask byte exceeds 1. A passing variant (`accepts_dirty`) serves every non-zero byte without declining, proving `declines` is permissive. Three broken variants must be caught: `declines_clean` declines on byte 1 (`wrong result`), `write_past_then_decline` writes past the output capacity before declining (`memory safety`), and `low_bit_only` tests only bit 0 of each mask byte (`wrong result`, caught on a `dirty_*` class).

An eighth fixture, `reverse_f32`, covers [aliased outputs](#aliased-outputs). Its `out` declares `alias="x"`. Its correct version swaps from both ends so it works out of place and in place; its broken variant (`wrong_in_place`) copies forward and is right whenever `out != x`, failing only on an `alias=true` case. Unbuilt selftest steps also confirm dirty byte generation, rejection of invalid `declines`/`alias`/`on=` combinations (including `declines` with `InOut` or `alias`), architecture scoping of `on=`, `Case` round-tripping of `alias=true`, and `HK_KERNEL_DECLINED` in `kernel.h`.

A sixth, `running_sum_f32`, covers [exact data for a tolerance](#exact-data-for-a-tolerance). It has `cumsum_f32`'s spec, tolerance and scale included, and adds two numbers left to right as NumPy does. Its broken variant leaves the element at index n / 2 + 1 out of the sum above 65,536 elements, where the float32 tolerance is wider than an element of random data. Not n / 2: a NaN placed in the middle would catch that without the exact cases. It passes every case but the exact ones, so it is caught only if the class the spec names in `exact_on` is tried at the large sizes and compared exactly there. A selftest step confirms that `exact_sum` keeps its promise for float32 and float64 at every size the judge checks and at the largest fresh size: nonzero whole numbers whose magnitudes add up to no more than 2<sup>digits</sup>.

[Values at the scalars' edges](#values-at-the-scalars-edges) has no fixture of its own: a kernel wrong only near an edge needs a histogram's rule for edges in assembly, twice. A selftest step builds a histogram spec with `edges` and inspects the values the class gives it, as described in that section. `clip_f32`, `clip_f64` and `histogram_f64` are what run it against kernels.

Four selftest steps also cover multi-process rounds, load warnings and the keep margin: `cores.throttle_warnings` warns at or above `_BUSY_LOAD` even when `core` is `None` (macOS), `bench.analyse_rounds` pools synthetic rounds across multiple baselines, `bench.compare_outcome` enforces the `COMPARE_MIN_GAIN` (`1.02x`) verdict boundaries, and `rounds.measure` runs `compress_f32` in two fresh subprocesses alongside naive C and the NumPy oracle.

[Above 65,536 elements](#above-65536-elements) is covered by `argmax_f32`'s variant `last_tie_large`, which takes the last of tied maxima from 1,048,576 elements on and is caught only by a class with ties at those sizes, and by a step that runs no kernel: on the histogram spec of the `edges` step, without its cap, whose input has 19 classes, `edges` among them, it confirms that in the default set every class meets a size above 65,536 and every positional class has its element in the middle of one; that each further set, the drawn ones included, meets all but one; that the further sets between them meet every class, positional ones in the middle; and that every size far from a power of two has cases in every set. Without the shift by set it fails: `neg_zero_at` would be the class every further set misses.

[The stack rule](#the-stack-rule) is covered by two more variants of `argmax_f32`, each beside its architecture's kernel. `unprobed_frame` lowers its stack pointer by two pages before its first store and is otherwise right, so only the rule catches it. `probed_frame`, in the fixture's `passing/` directory, lowers it by the same two pages in a loop that stores into each page, and must pass every case: the rule follows the loop. A step that builds nothing runs the rule on short disassemblies of both architectures, in llvm-objdump's and GNU objdump's spellings: a frame lowered in one step, in a probing loop, in a loop that touches nothing, by an amount in a register, a page on one path joined by more on another, pre- and post-indexed stores, `push` and `pop`, and an x86-64 store into the red zone below a stack pointer a page down. Each must be flagged exactly when it breaks the rule, so the reading of both architectures is tried on either machine.

The rule on compiled C has a fixture of its own, `frame_u8`, which ships as C on both architectures: sixteen tables of counters on the stack, eight pages, and a `switch` that clang lowers to a jump table inside the frame. Its `check` must pass with the judge's flags; compiled again without the compiler's probe (`-fno-stack-check` on macOS, without `-fstack-clash-protection` on Linux), the rule must flag it. In the same step every kernel that ships as C on the machine's architecture must keep the rule. A step that builds nothing reads synthetic listings of both architectures, in `judge/fixtures/listings/`: a frame probed by `___chkstk_darwin` or by a loop, each with a jump table, the same frames lowered in one step, a `___chkstk_darwin` of a size the rule cannot read, a call into a function of the listing, and calls outside it. The loop with its jump table is also read as an assembly kernel's, where it must be flagged.

A capacity that is a multiple of `n` (`capacity=Times(3)`) has no fixture of its own: a selftest step builds a spec with one and confirms that the output is sized at that many elements per element at several sizes, and that a factor that is not a whole number of at least 1 is refused. The kernels that use it, the stable `argsort` kernels, are what run it against guard pages.

| Broken variant | Must be caught by |
|---|---|
| Skips the last element when the size is not a multiple of the vector width | Correctness |
| Ignores NaN | Correctness |
| Returns the last of several tied maxima instead of the first | Correctness |
| Returns the last of several tied maxima from 1,048,576 elements on | Correctness, at a large size whose turn gives a class with ties |
| Only correct when the buffer is aligned | Correctness |
| Only correct when the buffer's elements are aligned to their size | Correctness, at an odd byte |
| Reads one vector past the end of the input | Memory safety |
| Writes one element past the used output | Memory safety |
| Writes one element past the capacity of a scratch output | Memory safety |
| Writes to an input buffer | Memory safety |
| Hard-codes the default value of a scalar | Correctness, in a non-default scalar set |
| Clears as many output elements as the default scalar value gives, when the case gives fewer | Memory safety, in a non-default scalar set |
| Reads one byte past an input whose length is a scalar | Memory safety |
| Handles the default number of elements of an input whose length is a scalar | Correctness, in a non-default scalar set |
| Clears at most 32 elements of an output sized by a scalar, more than any listed set gives | Correctness, in a drawn scalar set |
| Right on sorted input, and reads past the end of the array when it is not sorted | Memory safety, in a case without `prepare` |
| Leaves one element out of a running sum at large sizes, within the tolerance on random data | Correctness, on data the spec compares exactly |
| Quiets a signalling NaN as it copies (`quiets_signalling`) | Correctness, on a signalling NaN class |
| Writes every NaN as `np.nan` (`canonical_nan`) | Correctness, on a NaN pattern class |
| Declines on a clean mask byte (`declines_clean`) | Correctness |
| Writes past the output capacity and then declines (`write_past_then_decline`) | Memory safety |
| Tests only the low bit of each mask byte (`low_bit_only`) | Correctness, on a `dirty_*` class |
| Serves dirty mask bytes without declining (`accepts_dirty`) | Passes |
| Reverses forward, clobbering unread elements when `out == x` (`wrong_in_place`) | Correctness, on an `alias=true` case |
| Gives a wrong value from 1,048,576 elements on, above the size cap | Correctness, in a case above the cap |
| Overwrites a register it must preserve | Calling convention |
| Uses a register the platform reserves (`x18` on ARM64) | Lint |
| Uses an instruction outside the level (x86-64) | Lint |
| Lowers its stack pointer two pages at once before touching the stack (`unprobed_frame`) | Lint |
| The same frame lowered a page at a time, touching each page (`probed_frame`) | Passes |
| A kernel that ships as C with a frame of eight pages and a jump table (`frame_u8`) | Passes |
| The same C compiled without the compiler's stack probe | Lint |
| Returns without clearing the upper halves of the vector registers (x86-64) | Calling convention |
| Correct but slower than naive C | Speed report: shown as significantly slower |

The second half of the exit criterion is repeatability: ten consecutive `judge bench` runs of the correct fixture on an idle machine agree to within 3% at every size.

The fixtures test the judge. They are not candidates for shipping; phase 2 decides which kernels are worth writing.

## What agents get

Phase 1 also delivers the two documents that turn the judge into an agent loop. Their content follows directly from this design, so they are written alongside the implementation and not designed separately:

- **`AGENTS.md`:** the kernel contract, the assembly conventions for the platform, the judge commands, how to read a failure, the files that may be edited, and the one rule: keep a change only if `judge check` passes and `judge compare` says it is significantly faster, or, for a change a lint rule requires, not significantly slower.
- **Goal-spec template:** the prompt for a `/goal` run on one kernel. It sets out:
  - **The target.** A statistically significant overall speedup of at least 10% over naive C. This is a target given to the agent, not a threshold in the judge.
  - **Do not stop at the target.** After reaching 10% the agent keeps going until it has exhausted the optimisations it can think of.
  - **If the target cannot be reached.** The agent reports its best result and explains why 10% was not possible, for example that the compiler already vectorises the naive loop well, or that the operation is limited by memory speed.
  - **The log.** Every attempt goes into `attempts.md` with what was tried and what the judge said.
  - **The final report.** The best speedup with its confidence interval, the optimisations that worked, the ones that did not, and what was left untried.

## Per architecture

The stages above state rules. This section says how each platform enforces them. Both columns describe what is built. Why x86-64 is done this way is in [x86-64-design.md](x86-64-design.md#the-judge).

| | ARM64 on macOS | x86-64 on Linux |
|---|---|---|
| Kernel source | `kernels/<name>/arm64/kernel.s` | `kernels/<name>/x86_64/kernel.s`, GNU assembler in Intel syntax |
| Assembled by | The C compiler | GNU `as`, because it can be told which instructions exist |
| Naive C | `clang -O3 -mcpu=native` | `clang -O3 -march=native` |
| Lint: calls | `bl`, `blr` and their authenticated forms | `call` |
| Lint: system calls | `svc`, `hvc`, `smc` | `syscall`, `sysenter`, `int` |
| Lint: reserved register | `x18` | None |
| Lint: the stack rule | On the object, disassembled by llvm-objdump | On the object, disassembled by GNU objdump in Intel syntax. `push`, `pop` and the red zone below the stack pointer are followed |
| The stack rule on a kernel that ships as C | On clang's listing; a call to `___chkstk_darwin` is the probe | On clang's listing in Intel syntax; `-fstack-clash-protection` probes in a loop |
| Instruction-set level | Not needed: every Apple Silicon Mac runs what the M1 runs | The kernel is assembled a second time with x86-64-v3 stated, and anything the assembler then refuses fails as lint. The development machine runs newer instructions, so a crash cannot be relied on to catch one |
| Must be preserved | `x19` to `x28`, `x29`, the stack pointer, the low 64 bits of `v8` to `v15` | `rbx`, `rbp`, `r12` to `r15`, the stack pointer. Also: the direction flag clear, the rounding mode and exception masks unchanged, the upper halves of the vector registers cleared before returning, which the wrapper asks the processor about |
| Read-only constants | `__TEXT,__const` or `__TEXT,__literal16` | `.rodata` |
| Performance cores | The highest scheduling priority class | The timing thread pinned to one performance core. The core is claimed through a lock file, so judges running at once take different cores |
| Output placement | The same rule; no effect is known and none has been measured | The reason for the rule: an output just behind its input stalls the loop. See [Where the output buffer sits](#where-the-output-buffer-sits) |
| Object format | Mach-O: symbols start with `_`, libraries end in `.dylib` | ELF: plain symbol names, `.so`, and every kernel must declare that it needs no executable stack |
| Sign of a throttled machine | Low Power Mode | Turbo switched off, a power-saving governor or energy preference, a load average of 2 or more, or a core shared with another judge |
| Integer arguments | Eight in registers | Six in registers, a seventh and eighth on the stack |
| Leftover elements | A scalar loop, or a final vector that overlaps the previous one | The same, and possibly a masked load: [open issue 3](x86-64-design.md#open-issues) |

Everything else is the same on both: the cases, the guarded buffers, the comparison with NumPy, the statistics, the locked files, and the selftest's broken variants. The variant that uses a reserved register has no x86-64 counterpart. x86-64 has two of its own: one uses an instruction outside the level, and one returns without clearing the upper halves of the vector registers.

## Out of scope

- Hardware performance counters (cycles, cache misses). On macOS they need elevated privileges. Wall-clock time with the method above is enough for now.
- Timing in CI. Shared runners are too noisy. CI will run `judge check` and `judge selftest` without the speed fixture.
- Multi-dimensional or non-contiguous arrays. Kernels see flat, contiguous buffers; anything else falls back to NumPy in the binding.
- x86-64 was out of scope for phase 1. It is designed in [x86-64-design.md](x86-64-design.md) and summarised under [Per architecture](#per-architecture).

## Decisions made in review

| Question | Decision |
|---|---|
| Spec format | One Python file per kernel, holding the signature and the oracle. Provisional; changes when a kernel needs it to. |
| Win thresholds | None. The judge reports speedups with confidence intervals and significance; a person decides. |
| Memory rule | Strict: no reads outside the buffer. |
| Writes inside the output capacity | Allowed per buffer when the spec declares it `scratch`. Strict by default. The tail is then garbage, so the binding must return only the reported elements and must not use a scratch kernel on a caller's buffer or an exactly sized one. |
| Keeping edits during iteration | The agent keeps an edit when `judge compare` says it is significantly faster. |
| Agent target | At least 10% over naive C, then continue until options are exhausted. If 10% is not possible, report best effort and why. |
| Committing results | Committed for now; revisit later. |
| NumPy timing | Best effort: timed from Python with call overhead, labelled as such. Stricter if results warrant it. |
| Where timing outputs sit | The judge places them: clear of the inputs for every timing, and `run` adds a table with the output 16 bytes behind its input. |
| Fixture kernels | `argmax_f32`, `compress_f32` and `compress_scratch_f32`. |
