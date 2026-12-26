# Kernels

One directory per kernel:

```
kernels/<name>/
  spec.py          signature, NumPy oracle, correctness mode
  naive.c          the simplest correct C loop
  arm64/kernel.s   hand-written NEON; absent for a kernel that is its naive C
  arm64/attempts.md    log of what was tried on ARM64 and what the judge said
  x86_64/kernel.s  hand-written AVX2
  x86_64/attempts.md   the same for x86-64
```

The judge finds a kernel by its name, here first and then in [`prototypes/lazy/kernels/`](../prototypes/lazy/kernels/README.md), which holds the fused kernels of the lazy layer's prototype laid out the same way. Both are locked to `main` alike, and the package builds from this directory alone.

A kernel without a `kernel.s` for the architecture of the machine is a C kernel there: `uv run judge check <name>` verifies its `naive.c` against NumPy, and `uv run judge run <name>` reports the C against NumPy.

## Adding a kernel

1. A person writes `spec.py` and `naive.c`. Working examples are in `judge/fixtures/`.
2. Check the reference: `uv run judge check <name> --unlocked` builds `naive.c` against the spec and runs every correctness case on it. It must pass before any assembly is written.
3. Merge `spec.py` and `naive.c` to `main` through a pull request. From then on they are locked.
4. Start a `/goal` run using [docs/goal-spec-template.md](../docs/goal-spec-template.md).

## Scalar arguments

A `Scalar` has a default value, and the oracle receives the scalars after the arrays: `oracle(x, lo, hi)`. A kernel is verified only for the combinations of scalar values its spec lists, so list the ones that matter in `scalar_sets`: values that select a different path through the kernel, zeros of both signs, infinities, the smallest and largest sizes. Keep every combination inside the kernel's domain, and say in the spec's docstring what that domain is. Mark a set `timed=True` when its speed can differ from the default's. `kernels/clip_f64/spec.py` and `kernels/histogram_f64/spec.py` are working examples; the design is in [docs/judge-design.md](../docs/judge-design.md#scalar-sets).

A spec with `distributions` times each of them with every timed set, so each must be valid input for every timed range. Where callers pass a shape of input that only one set's scalars admit, give that set distributions of its own, timed with it alone: `ScalarSet("byte_span", {"lo": -8, "span": 256}, timed=True, timed_distributions={"spread": _spread})` in `kernels/unique_i64/spec.py` times labels spread over the whole range of 256 values, which the default range of ten does not hold. The names must differ from the kernel's own distributions. The design is in [docs/judge-design.md](../docs/judge-design.md#scalar-sets).

Give the spec a `draw_scalars(rng)` as well, which draws one combination at random from a NumPy `Generator` and returns it as a dict, as a listed set gives one. The judge draws four on every run from the fresh seed and checks each as a listed set (`scalars=drawn:<seed>:<i>` in a case description; `--case` draws it again), so that a combination nobody listed is tried too. Keep every draw inside the domain the spec's docstring states, and reach its extremes on purpose: `judge/draws.py` has counts whose scale is uniform, floats of every magnitude and the special values, and finite ranges from the ordinary to the ends of the type. The judge refuses a spec whose draws name an unknown scalar or give a count that is negative or not whole. Drawn sets are not timed. The design is in [docs/judge-design.md](../docs/judge-design.md#drawn-scalar-sets).

## A second length

A kernel with two lengths that vary independently, such as a sorted array and the needles searched for in it, declares one of them as its `Size` and the other as an integer `Scalar` that sizes a buffer: `In("v", "f64", len="needles")`, `Out("out", "i64", capacity="needles")`, `Scalar("needles", "usize", 64)`. Make the `Size` the length that selects the kernel's code path, because it is the one swept exhaustively and timed across sizes. List in `scalar_sets` every value of the other length that matters: zero, one, and the counts either side of each group width the kernel works in. Mark timed one count for each kind of path it chooses, fewer than a group among them: a path no timed set reaches is one `compare` cannot see. Where callers pass an input in an order a kernel could use, such as `np.interp`'s queries in increasing order, a timed set can take that input in a value class instead of random data: `ScalarSet("ordered", {"queries": 20000}, timed=True, timed_classes={"x": "asc"})`. `kernels/searchsorted_f64/spec.py` is a working example; the design is in [docs/judge-design.md](../docs/judge-design.md#a-second-length).

## Values drawn from another argument

Random needles never equal an element of a random array, and a search answers differently for a needle that does. Declare `In("v", "f64", len="needles", draws_from="a")` and the judge also fills `v` with elements of `a` as the kernel receives it (`v=from_a` in a case description), at every size and in every scalar set, from an `a` with repeated values as well as a random one. The source must be another input of the same element type. `kernels/searchsorted_f64/spec.py` and `kernels/interp_f64/spec.py` are working examples; the design is in [docs/judge-design.md](../docs/judge-design.md#values-drawn-from-another-argument).

## A NumPy routine that branches on the data

The judge times every contender on a few inputs that fit the fastest cache, called over and over. Where NumPy's routine branches on the values, as a sort, a binary search or a boolean index does, the processor learns those few inputs' branches and NumPy looks faster than it is. Declare `Kernel(numpy_branches=True)` and the judge times the NumPy column, alone, on fresh inputs of its own, up to 8 MB or 1,024 of them; the report says so under its table. To find out whether a routine branches, time NumPy on the judge's pool and on fresh inputs, and on copies of the judge's pool to tell the cache's share from the predictor's. `kernels/searchsorted_f64/spec.py` and `kernels/compress_f64/spec.py` are working examples; the design and the survey of every spec are in [docs/numpy-pool-design.md](../docs/numpy-pool-design.md).

## Values at the scalars' edges

A kernel whose answer changes at values the scalars give, such as a histogram's bin edges or `clip`'s bounds, goes wrong within rounding distance of them, and random data seldom lands there. Declare `In("x", "f64", edges=fn)`, where `fn` takes the scalars as the oracle does and returns those values, and the judge also fills `x` with values on them and up to four floating-point steps either side (`x=edges` in a case description), in every scalar set. Return the values the kernel really compares with: for a histogram, the edges NumPy computes (`np.histogram_bin_edges`), not ones of your own. `kernels/histogram_f64/spec.py` and `kernels/clip_f64/spec.py` are working examples; the design is in [docs/judge-design.md](../docs/judge-design.md#values-at-the-scalars-edges).

## NaNs of several bit patterns

Every NaN the general classes make is `np.nan`. Every floating-point input also gets quiet NaNs with a payload, `-np.nan` and signalling NaNs (`x=nan_payload_some`, `x=nan_signalling_at@3`) by default, one pattern to an array, compared byte for byte. Opt out with `nan_patterns=()` or a subset such as `nan_patterns=(NAN_PAYLOAD, NAN_NEGATIVE)` only where NumPy itself has no single answer ([issue 272](https://github.com/sofeikov/hotkernels/issues/272)). The design is in [docs/nan-patterns-design.md](../docs/nan-patterns-design.md) and [docs/decline-design.md](../docs/decline-design.md).

## Dirty boolean masks, declines, and aliased outputs

Every `bool` input is also tried with bytes from 2 to 255 (`dirty_some`, `dirty_all`, `dirty_at`), which NumPy treats as `True`.

- **Declining.** A kernel that hands back rare inputs (a mask byte above 1, a signalling NaN, a non-finite sum) declares `Kernel(declines=Declines(when=fn, why=text))`, returns `usize` or `i64`, and signals a decline by returning all ones (`SIZE_MAX` or `-1`; `HK_KERNEL_DECLINED` in `naive.c`). A kernel that would return `f32`/`f64` writes its result to `Out("result", dtype, capacity=1)` and returns `usize` (`0` on success). `declines` is refused beside `InOut` or an `alias` output, because a kernel writing into caller memory cannot decline half-way. `judge/fixtures/compress_decline_f32/` is a working example.
- **Aliasing.** A kernel that supports `out=x` declares `Out("out", dtype, alias="x")` (optionally scoped with `on=("x86_64",)`). On active architectures the judge also runs `alias=true` cases with both pointers targeting the same writable guarded buffer. `judge/fixtures/reverse_f32/` is a working example.

The full design is in [docs/decline-design.md](../docs/decline-design.md).

## Inputs outside the domain

`prepare=np.sort` keeps a search's array sorted, but a caller can pass an unsorted one: NumPy does not check, and neither does the binding. The kernel must then stay inside its buffers, whatever it returns. Declare `In("a", "f64", prepare=np.sort, unprepared=True)` and the judge also runs the kernel on the array as generated (`unprepared=a` in a case description), at every size where a kernel is likely to change path and in every scalar set, checking memory safety and the calling convention and not the result. Give a function instead of `True` when the binding screens part of the domain: it is applied in place of `prepare`. `kernels/searchsorted_f64/spec.py` and `kernels/interp_f64/spec.py` are working examples; the design is in [docs/judge-design.md](../docs/judge-design.md#inputs-outside-the-domain).

## A size cap

`check_max_n=65537` stops the full sweep of cases at that size, for a kernel whose full sweep at millions of elements costs too much. Timing still covers every size. A path that starts above the cap is then not compared at all, so add `large_checks=True`: the judge also compares a thin sweep above the cap, either side of each power of two up to 4,194,305 elements and at five sizes far from a power, in every scalar set, the drawn ones included, with random data and one more class in turn at each size, the drawn cases, and every class of the inputs whose length is a scalar. They are ordinary cases with a size above the cap. `kernels/interp_f64/spec.py` is a working example; the design is in [docs/judge-design.md](../docs/judge-design.md#above-the-size-cap).

## A tolerance, and data it does not need

A kernel that regroups floating-point arithmetic, such as a running sum, is compared within a tolerance: `mode={"tolerance_ulp": 4, "scale": fn}`. The tolerance grows with the size of the problem, and at large sizes it can be wider than the error of a wrong answer. Where some data makes every order of the arithmetic exact, name its value class in `"exact_on"` and the judge compares the kernel exactly on it, at every size: `exact_sum`, whole numbers whose every sum is exact, for a sum. A mean or a product is not exact on it, so name only what holds for your kernel. `kernels/cumsum_f32/spec.py` is a working example; the design is in [docs/judge-design.md](../docs/judge-design.md#exact-data-for-a-tolerance).

## Scratch output

By default a kernel may write only the output elements it reports. Declaring an output as `Out(..., used=USED_RETURN, scratch=True)` lets the kernel and `naive.c` write anywhere inside the buffer's capacity; only the reported elements are compared with NumPy. Use it when the fast way to produce variable-length output stores more than it keeps, as mask selection does. `judge/fixtures/compress_scratch_f32/` is a working example.

A kernel that needs working memory in proportion to its input gets it the same way, with a capacity that is a multiple of `n`: `Out("out", "i64", capacity=Times(3), used=USED_RETURN, scratch=True)` is room for three elements per element of input, of which the kernel reports the first `n`. `kernels/argsort_f64/spec.py` is a working example.

It has a cost: the rest of the buffer holds leftover values afterwards, so whatever calls the kernel must allocate the full capacity, return only the reported elements, and never run a scratch kernel on a buffer that belongs to the caller. The trade-offs are set out in [docs/judge-design.md](../docs/judge-design.md#scratch-output-writing-inside-the-capacity).

## Families

Some kernels are copies of one another in which an instruction, a constant or an element width was changed by hand. Nothing lets two kernels share source, so a gain or a fix found in one is carried to the others by hand, in a run of its own on each. Each member's `attempts.md` names its siblings on its first lines, for the architecture the log is about.

The table lists the pairs whose `kernel.s` files, with registers, lane widths, numbers and the kernel's name blanked, are alike in about four lines in five or more (checked by diffing the files of both architectures). A change in one is carried to the other by the same edit, then checked with `check` and `compare --against HEAD` on that kernel.

| Family | Members | Architecture | What differs |
|---|---|---|---|
| Direction | `argmax_f32` and `argmin_f32`, `argmax_f64` and `argmin_f64` | both | The compare predicates, the NaN constant, one branch |
| Direction | `nanmax_all_f64` and `nanmin_all_f64`, `nanmax_rows_f64` and `nanmin_rows_f64`, `nanmax_cols_f64` and `nanmin_cols_f64` | both | `max` and `min`, the infinity the accumulator starts from |
| Direction | `maximum_reduce_f64` and `minimum_reduce_f64`, `fmax_reduce_f32` and `fmin_reduce_f32` | x86-64 | `max` and `min` |
| Side | `searchsorted_f32` and `searchsorted_right_f32`, `searchsorted_i64` and `searchsorted_right_i64` | both | A strict compare and one that is not, and the conditional move after it |
| Side | `searchsorted_f64` and `searchsorted_right_f64` | ARM64 | The same |
| Element width | `argmax_f32` and `argmax_f64`, `argmin_f32` and `argmin_f64` | x86-64 | `ps` and `pd`, the scale, the lane count |
| Element width | `clip_f32` and `clip_f64`, `cumsum_f32` and `cumsum_f64` | both | Lane counts, shifts and the element size |
| Element width | `fmax_reduce_f32` and `fmax_reduce_f64`, `fmin_reduce_f32` and `fmin_reduce_f64` | ARM64 | Lane counts and the across-lanes reduction |
| Element width | `maskfill_f32` and `maskfill_f64` | ARM64 | The size and the register of the stores, the shift that makes an address |
| Element type | `count_nonzero_f64` and `count_nonzero_i64`, `bincount_i16` and `bincount_i64` | x86-64 | The compare or the width of the load and the offsets |
| Start index | `nonzero_bool` and `nonzero_from_bool` | both | The second takes the index of its first mask byte |

The same name on the other architecture is not necessarily a copy: `searchsorted_f64` and `searchsorted_right_f64` on x86-64, `argmax_f32` and `argmax_f64` on ARM64, and the `fmax_reduce` and `fmin_reduce` pairs on ARM64 are separate designs.

Some kernels serve one operation at several widths without being copies: `compress_f32`, `compress_f64`, `compress_i16` and `compress_u8`, `where_f32` and `where_f64`, `sum_f32` and `sum_f64`, `isin_i32` and `isin_i64`. Their assembly differs by more than a width (other block sizes, lookup tables or algorithms), so a change to one is an idea to try on the others, not an edit to copy.

A change carried to a sibling is a change like any other: it is kept only if that sibling passes `check` and `compare` reports `significantly faster`, and the attempt is logged in the sibling's `attempts.md`. A sibling that does not gain from it records why.
