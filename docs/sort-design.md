# Sorting: a stable `argsort` kernel

This is a proposal, built in the same pull request: the maintainer asked for one pull request per issue, so the document is its first commit and the code follows it. Where the building departed from the proposal, [What changed in the building](#what-changed-in-the-building) says so, and [Status](#status) holds the result against the exit criterion.

It answers [issue 188](https://github.com/sofeikov/hotkernels/issues/188): two of the five applications of the [applications study](applications-findings.md) spend more of their time sorting than doing anything else, and no kernel sorts. The issue asks for a survey entry first and leaves to the maintainer whether a sort kernel belongs in the project. This document makes the case that it does, for the stable sort, and says what is left out and why.

Every figure here is ARM64's, measured on an Apple M1 Pro with NumPy 2.5.5, on a machine in use (load average 3 to 5), so the ratios are what to read.

## Summary

- **A stable `argsort` of 64-bit keys by radix sort is exact and about ten to twenty times faster than NumPy's.** NumPy sorts float64, int64 and uint64 stably with timsort: 120 ms for a million random float64. A least-significant-digit radix sort that carries each element's index with its key takes 7 ms, and returns the same array in every case, ties, NaNs and zeros of both signs included.
- **Stable is the kind that can be exact.** A stable sort has one right answer. The default kind is not stable, and which of two equal elements NumPy's quicksort puts first depends on its partitioning; no other algorithm reproduces that. So the kernels serve `kind='stable'`, `kind='mergesort'` and `stable=True`, and this proposal left the default kind to NumPy. See [The default kind](#the-default-kind): it is served since where no two elements are equal, by [argsort-default-design.md](argsort-default-design.md).
- **Three kernels, `argsort_f64`, `argsort_i64` and `argsort_u64`, as C.** The gain is the algorithm, and the loops that carry it are bound by memory, not by instructions. They ship as their C on both architectures, as `cast_u8_f32` does on ARM64.
- **One method hook, on `ndarray.argsort`.** NumPy 2.5 no longer sorts through the per-type function table the `argmax` kernels are hooked into, so the hook is on the method, which `np.argsort` calls.
- **One addition to the judge's spec format**: an output buffer whose capacity is a multiple of `n`, so that a kernel can be lent working memory in proportion to its input.
- **What it is worth.** The four `argsort` calls of `sklearn_metrics` are half of that application, and it runs 1.87x faster with them served: 998 ms to 533 ms, where it gained 3% before.
- **`datetime64` and `timedelta64` reach the int64 kernel** since [issue 465](https://github.com/sofeikov/hotkernels/issues/465), for the stable kinds of `np.argsort` and, on ARM64, the default kind, on each time less one, which puts NaT last where NumPy puts it. See [Times](#times-datetime64-and-timedelta64).
- **Two more stable sorts reach the same kernels** since [issue 208](https://github.com/sofeikov/hotkernels/issues/208): `np.sort(x, kind='stable')` and `x.sort(kind='stable')`, by moving the elements through the kernel's answer, and `np.lexsort`, through the type slot it still reads. Both are exact by construction. See [Stable sorts that reach no `argsort`](#stable-sorts-that-reach-no-argsort).

## What was measured

### The applications' calls

A trace of every sort NumPy ran, taken by wrapping NumPy's sort loops for the purpose (not part of the package):

| Application | Calls | Served by this design |
|---|---|---|
| `sklearn_metrics` | 4 × `argsort`, float64, 1,000,000 elements, stable (`xp.argsort(y_score, stable=True, descending=True)` in `_binary_clf_curve`, which for NumPy becomes a stable sort of `np.flip(y_score)`) | Yes |
| `sklearn_metrics` | 300,000 × `argsort`, float64, 10 elements, stable (one call, `axis=1`, in `top_k_accuracy_score`) | No: rows of ten, served since by the loops of [short-row-sort-design.md](short-row-sort-design.md) |
| `trimesh_mesh` | 2 × `argsort`, uint64, 245,760 elements, stable; 1 × 1,532 elements | Yes |
| `trimesh_mesh` | 2 × `argsort`, uint64, 245,760 elements, and 2 × int64, 40,962 elements, default kind | No: not stable |
| `trimesh_mesh` | 617,463 × `sort`, int64, 2 elements, default kind (one call, `np.sort(edges, axis=1)`) | No: rows of two, served since by the loops of [short-row-sort-design.md](short-row-sort-design.md) |

### NumPy against a radix sort

Stable `argsort`, NumPy against the prototype of the kernel, both called on the same array:

| Elements | Data | NumPy | Radix sort | Faster by |
|---|---|---|---|---|
| 1,000,000 | float64, uniform in [0, 1) | 124.7 ms | 6.97 ms | 17.9x |
| 1,000,000 | float64, the scores of `sklearn_metrics` | 125.0 ms | 6.99 ms | 17.9x |
| 1,000,000 | float64, normal | 122.2 ms | 9.96 ms | 12.3x |
| 1,000,000 | int64, the whole range | 128.0 ms | 7.75 ms | 16.5x |
| 1,000,000 | int64 in [0, 1000) | 102.0 ms | 1.39 ms | 73x |
| 100,000 | float64, uniform | 9.33 ms | 0.65 ms | 14.3x |
| 16,384 | float64, uniform | 1.22 ms | 0.116 ms | 10.6x |
| 4,096 | float64, uniform | 244 µs | 29.4 µs | 8.3x |
| 1,000 | float64, uniform | 37.6 µs | 9.5 µs | 4.0x |

NumPy's default `argsort` (introsort) takes 83 ms for the million float64 and 67 ms for the int64, so the radix sort is also ten times faster than the sort it does not replace.

### Where NumPy's timsort is fast

Timsort is quick on input that is already in order, and only there:

| 1,000,000 float64 | NumPy stable `argsort` |
|---|---|
| Random | 120 ms |
| Sorted | 0.98 ms |
| Reversed | 1.23 ms |
| All equal | 1.01 ms |
| Sorted, then 1,000 random elements appended | 3.07 ms |
| Sorted, then 100,000 random elements appended | 13.6 ms |
| Sorted, with 10 random pairs swapped | 6.6 ms |
| Two sorted halves | 7.4 ms |
| 1,024 sorted runs | 70.3 ms |

Merging is what is slow: two sorted halves already take as long as the radix sort takes on random data. So NumPy wins only when nearly the whole array is one run, and the binding can tell that without reading the array (below).

## The kernel

`size_t argsort_f64(const double *x, int64_t *out, size_t n)`, and the same for `int64_t` and `uint64_t` keys. It writes to `out[0..n)` the indices that sort `x` stably, and returns `n`. `out` has room for `3n` elements; the kernel uses the rest as working memory.

### Keys

Each element becomes an unsigned 64-bit key whose order is NumPy's order:

- **uint64**: the element.
- **int64**: the element with its sign bit inverted.
- **float64**: a double is a sign and a magnitude, and magnitudes order like the values they stand for. A positive number's key is 2^63 plus its magnitude and a negative number's 2^63 minus it. NumPy's comparison calls `-0.0` and `+0.0` equal, and any two NaNs, and a stable sort must keep equal elements in their original order, so they must get equal keys: both zeros have magnitude 0 and so the same key, and every NaN, whatever its sign and payload, gets the largest key there is, which also puts NaN last, where NumPy puts it.

Two elements compare equal for NumPy exactly when their keys are equal, and less exactly when the key is less. A stable sort is determined by that order, so any stable sort by key returns what NumPy's timsort returns.

### The sort

A least-significant-digit radix sort: one counting pass per digit, each stable, from the lowest digit up.

- **Only the bits that differ are sorted.** One pass over the keys ORs and ANDs them; the bits between the lowest and the highest that differ are the window. Integers in a small range have a narrow window and need one or two passes.
- **One 64-bit word per element.** A pass moves the key and the index. Once a digit has been sorted on, its bits are not needed again, so a word holds the remaining key bits above the index: for a million elements the index takes 20 bits and leaves 44 for the key. When the window is wider than that, the first pass sorts on as many low bits as must go (up to 13), reading the keys from `x` and writing packed words. When even that is not enough (full-range integers from about 8,000 elements up), the first pass writes pairs of words and the second packs them.
- **Digits of 11 bits**, 8 below 2,048 elements. All the counts are taken in one pass before the first scatter, and a pass in which every element has the same digit is skipped.
- **The last pass writes indices alone** into `out[0..n)`. The buffers are chosen by the parity of the number of passes so that it lands there without a copy.
- **Sixteen elements or fewer are sorted by insertion.**

The counts live on the stack: about 96 KB. Nothing is written outside `out`.

### What it needs of its caller

- `out` has `3n` elements and belongs to the caller of the kernel, not to the user: it is a scratch output in the judge's sense.
- `n` is below 2^26 (67 million). Above it the pairs' first two passes would need digits wider than 13 bits.

## The judge

The spec format gains one thing: `Out("out", "i64", capacity=Times(3), used=USED_RETURN, scratch=True)`, an output whose capacity is a multiple of the `Size` argument. A kernel reports `n` elements; they are compared with the oracle, `np.argsort(x, kind="stable")`; the rest of the buffer is working memory the kernel may leave in any state, which is what a scratch output already means. Nothing else in the judge changes. Value classes for float keys already include NaN, infinities, both zeros and ties.

The alternative was a second writable buffer argument. The judge supports one output per kernel, and lifting that touches the worker, the glue and the timing harness for something no other kernel needs.

## The binding

### The hook

NumPy 2.3 reached every sort through the element type's function table (`PyArray_ArrFuncs.argsort`), where a type-slot hook like `argmax`'s would have served every caller. NumPy 2.5 does not: `PyArray_ArgSort` asks the type for a sort method object held in a private structure (`NPY_DT_SLOTS(dtype)->argsort_meth`) and the table is read only by `np.lexsort`. A probe that replaced the table's entries saw `np.lexsort` and nothing else.

So the hook is a method hook on `ndarray.argsort`, the kind `cumsum` and `searchsorted` have. `np.argsort(x, kind=...)` calls the method, as do `np.unique(x, return_index=True)` and scikit-learn.

It takes the kernel when:

- the array is exactly an `ndarray`, one-dimensional, contiguous, of float64, int64 or uint64 in native byte order;
- `kind` is the string `'stable'` or `'mergesort'` with `stable` absent or None, or `kind` is absent or None and `stable` is `True`;
- `axis` is absent, -1 or 0; `order` is absent or None; `descending`, where NumPy has it, is absent, None or False;
- it has at least `ARGSORT_MIN_N` and fewer than 2^26 elements;
- it is not nearly one run already (next section).

Everything else goes to NumPy unchanged. The result is a new `intp` array. The binding allocates `3n` words, runs the kernel with the interpreter lock released, and copies the first `n` into the result.

### Input that is already in order

A run long enough for NumPy to win covers nearly the whole array, so it contains the middle element. The binding starts at the middle and walks outwards while the elements are in order (non-decreasing, or strictly decreasing). On random data that stops after a few elements. If the run it finds leaves out fewer than one element in 32, the call is NumPy's; otherwise the kernel's. The walk costs time only on input NumPy is about to sort in a millisecond.

As built, the look counts falls from the start instead ([What changed in the building](#what-changed-in-the-building)). When both ascending and descending checks report `STABLE_SHUFFLED`, a second check samples `STABLE_LOCAL_WINDOWS` (128) evenly spaced windows of `STABLE_LOCAL_WINDOW` (32) elements (or the full array when `n <= 4096`). If no pair at distance `STABLE_LOCAL_GAP` (12) inside a window is inverted and every window's minimum is at least the previous window's maximum, the look returns `HK_STABLE_LEAVE` with `*spread = false` so NumPy's timsort runs on locally-jittered ascending arrays. The long-run check also feeds the default kind of `argsort`, which takes an array nearly in order on ARM64 from 4,096 elements when an element outside the run belongs past the run's middle: NumPy's quicksort, unlike its timsort, is slow there ([argsort-default-design.md](argsort-default-design.md#input-nearly-in-order)).

### The default kind

`np.argsort(x)` with no `kind` is the common spelling, and this proposal did not serve it. On an array with no two equal elements every correct sort returns the same permutation, so the kernel's answer would be NumPy's; with ties it is a correct sort and not NumPy's permutation. Two ways to serve it exist and neither is in this proposal:

1. **Sort, then verify there were no ties**, and hand the call to NumPy if there were. Exact, and a loss of the radix sort's time (about 8% of NumPy's) on every array with ties that a cheap test beforehand does not catch.
2. **Under `install(inexact=True)`**, without verification. The kernel is then exact for one kind and inexact for another, which `report()` has no way to say.

Both are in [issue 207](https://github.com/sofeikov/hotkernels/issues/207). The first was chosen and is built, on ARM64: [argsort-default-design.md](argsort-default-design.md). On x86-64 NumPy's vector sort is faster and the call stays NumPy's. `np.sort(x, kind='stable')` and `np.lexsort`, which still reads the type's table and passes an index array that is not in order, were [issue 208](https://github.com/sofeikov/hotkernels/issues/208) and are served since ([below](#stable-sorts-that-reach-no-argsort)), and the rows of two that `trimesh` sorts were [issue 209](https://github.com/sofeikov/hotkernels/issues/209) ([short-row-sort-design.md](short-row-sort-design.md)).

## Exit criterion

1. `uv run judge selftest` passes with the spec format's addition.
2. `uv run judge check` passes for the three kernels, and `uv run judge run` reports each faster than NumPy from 1,024 elements up.
3. `uv run delivery check` passes with cases for `argsort`: every kind and spelling, ties, NaNs, both zeros, sorted and nearly sorted input, sizes either side of each limit.
4. `uv run delivery time` shows no `argsort` statement slower than NumPy at any size it measures.
5. `sklearn_metrics` runs measurably faster with hotkernels than without.
6. `report()` shows the three kernels and counts their calls.

## Status

Against the [exit criterion](#exit-criterion), on an Apple M1 Pro with NumPy 2.5.5. Other work was running on the machine throughout (load average 5 to 17), so every timing is indicative and the ratios are what to read.

| # | Criterion | Result |
|---|---|---|
| 1 | `judge selftest` passes with the spec format's addition | Met. Two steps were added for `Times`: its sizes, and that a bad factor is refused |
| 2 | `judge check` passes for the three kernels, and `judge run` reports each faster than NumPy from 1,024 elements up | Met, with `--unlocked`, because the kernels are not on `main`: 22,696 cases for `argsort_f64` and 9,208 each for the integer kernels. Faster than NumPy at every size timed, from 16 to 16,777,216; the table is below |
| 3 | `delivery check` passes with cases for `argsort` | Met. 13,015 cases for `argsort`, 2,597 of them taken by a kernel; the whole check and the check on NumPy 2.3.0, the oldest the package installs on, pass |
| 4 | `delivery time` shows no `argsort` statement slower than NumPy at any size it measures | Not met for one statement. An array sorted but for its last hundredth is left to NumPy, and the look that decides it costs 3.6% to 5.4% of the call at 4,096 and 1,048,576 elements (3.88 ms to 4.04 ms at the larger). Every statement a kernel takes is faster, and the others left to NumPy are within 2% |
| 5 | `sklearn_metrics` runs measurably faster with hotkernels than without | Met: 997.5 ms on plain NumPy, 532.8 ms installed, 1.87x, with identical results. The study recorded 1.03x. `trimesh_mesh`, whose three stable sorts of uint64 keys are taken, ran at 1.25x where the study recorded 1.12x; that one was not run both ways in one session, so it is weaker evidence |
| 6 | `report()` shows the three kernels and counts their calls | Met: three rows, `np.argsort, stable` for float64, int64 and uint64, implementation C, result exact |

The kernels alone, from `uv run judge run <kernel> --unlocked`, NumPy timed from Python:

| Elements | float64, uniform | float64, normal | int64, the whole range | int64 below 1,000 | uint64, the whole range |
|---|---|---|---|---|---|
| 16 | 19.9x | 20.5x | 21.0x | 20.7x | 21.2x |
| 64 | 1.69x | 1.39x | 1.12x | 8.02x | 1.10x |
| 1,024 | 4.71x | 3.38x | 3.69x | 12.2x | 3.72x |
| 16,384 | 11.1x | 8.14x | 7.71x | 38.6x | 7.72x |
| 262,144 | 14.8x | 11.0x | 11.7x | 61.6x | 12.1x |
| 1,048,576 | 17.3x (7.52 ms) | 13.4x (9.45 ms) | 17.3x (8.55 ms) | 64.9x (1.84 ms) | 14.7x (7.90 ms) |
| 16,777,216 | 16.9x | 15.2x | 43.7x | 242x | 42.8x |

From Python, with `uv run delivery time --only argsort`:

| Statement | Data | 4,096 elements | 1,048,576 |
|---|---|---|---|
| `np.argsort(x, kind='stable')` | float64, normal | 6.13x | 13.0x (125 ms to 9.62 ms) |
| `np.argsort(np.flip(x), kind='stable')` | float64, a reversed view | 6.04x | 13.1x |
| `np.argsort(x, kind='stable')` | int64, the whole range | 5.77x | 15.8x |
| `np.argsort(x, kind='stable')` | int64, ten values | 14.2x | 28.5x (67.5 ms to 2.37 ms) |
| `np.argsort(x, kind='stable')` | uint64, the whole range | 6.07x | 15.4x |
| `np.argsort(x, kind='stable')` | float64, already sorted | 1.94x | 2.03x (1.02 ms to 0.51 ms) |
| `np.argsort(x, kind='stable')` | float64, sorted but for the last hundredth: left to NumPy | 3.6% slower | 4.2% slower |
| `np.argsort(x)` | float64, the default kind: left to NumPy | 2.0% slower | 1.4% slower |

Between the judge's figure and Python's lie the memory for the call and two copies: at a million float64 the kernel takes 7.5 to 9.5 ms and the statement 9.6 ms.

Not done, and owed:

- **Figures on a quiet machine.** Every figure above, the README's table and the recorded survey run were taken with other work running. The commands are `uv run judge run argsort_f64 --unlocked` (and `_i64`, `_u64`), `uv run delivery time --only argsort`, `uv run survey run --only argsort --out apple-m1-pro-argsort` and `uv run --group apps delivery apps --only sklearn_metrics`.
- **x86-64.** The kernels ship as their C there and have not been run on an x86-64 machine: not checked, not timed. `kernels/argsort_*/x86_64/attempts.md` say what to time first. Their wheel needs clang ([What changed in the building](#what-changed-in-the-building)).
- **A locked run and recorded results.** The judge ran `--unlocked` because the specs are new, and nothing is under `results/` or `delivery/results/` for these kernels yet.

## What changed in the building

| Proposed | Built | Why |
|---|---|---|
| The key of a negative float is its bits inverted | It is 2^63 minus its magnitude | Inverting turns the zero low bits of a whole number into ones, so whole numbers of both signs had keys that differ in all 64 bits: 15.2 ms for a million of them, against 4.7 ms with the subtraction. It also gives both zeros one key without a test |
| The binding walks out from the middle element to find one long run | It counts falls from the start, at most eight, measures the run that begins at the last fall in the first thirty-second of the array, and on `STABLE_SHUFFLED` runs a local-jitter window check (`STABLE_LOCAL_WINDOWS = 128`, `STABLE_LOCAL_WINDOW = 32`, `STABLE_LOCAL_GAP = 12`) | The walk from the middle missed the commonest ordered input: a sorted array with one pair of elements swapped has no long run through its middle, takes NumPy 1.2 ms and the kernel 7. And a comparison per element cost 0.5 ms per million on sorted input, half of NumPy's whole time; the scan now passes over 64 elements at a time and costs 0.16 ms. The local-jitter check catches globally ascending arrays with local noise (such as `np.arange(n) + rng.normal(0, 0.3, n)`) where NumPy's timsort beats radix sort |
| Input already in order is NumPy's | A sorted array is answered `0, 1, 2, ...` by the hook, and a strictly descending one `n-1, ..., 0` | Once the scan has reached the end without a fall the answer is known. From Python a million sorted float64 take 0.5 ms, against NumPy's 1.0 ms |
| The kernel reads the caller's array | It reads a copy the binding makes: four words of memory per element, not three | The kernel reads its input three times and sizes the places it scatters to from the first reading. An array that changes in between can send a write outside its buffers. `argmax` has the same exposure and keeps the interpreter lock; a sort of a million elements is too long to hold it, and a copy made under the lock is safe against every writer for about a fiftieth of the sort |
| A contiguous array | Any one-dimensional layout: a view with a step, a reversed view, an unaligned buffer | Found by running the application the kernel was written for. scikit-learn's metrics do not call `np.argsort(scores, kind="mergesort")`, as the trace of sort loops suggested; they sort `np.flip(scores)`, a reversed view, through its array-API layer, and the first build left all four calls to NumPy (1.02x). The kernel sorts a copy in any case, so the copy is made element by element for such a view. NumPy copies it before sorting too |
| `ARGSORT_MIN_N`, to be measured | 256 | From Python the kernel was level with NumPy at 128 elements (0.95x to 1.30x by element type), 1.2x to 1.6x faster at 192 and 1.6x to 1.95x at 256. At 64 and 96 it took up to 1.6 times as long: NumPy sorts so few by insertion |
| `descending` absent, None or False | Absent | NumPy 2.3, the oldest the package installs on, has no such parameter and raises for it. A call one supported NumPy rejects is not the hook's to take |
| The counts take about 96 KB of stack | 112 KB | Two tables for digits of up to 13 bits and six for 11 |
| Each attempt on a kernel is judged by `uv run judge compare` | The attempts were timed in a harness outside the repository, and the result by `uv run judge run` | `compare` builds a `kernel.s` at two revisions; a kernel that is its C has none. The logs say which figures are which |
| Nothing about the Linux wheels | The argsort kernels ship as C on x86-64 and need the wheel build to use clang | [release-design.md](release-design.md#more-than-one-platform) allows gcc there only while no kernel ships as C on x86-64. The change is made by the pull request for [issue 189](https://github.com/sofeikov/hotkernels/issues/189), whose `unique_i64` is the first such kernel and which is below this one in the stack |
| Three follow-ups in one issue | Three issues | The default kind ([207](https://github.com/sofeikov/hotkernels/issues/207)), `np.sort(x, kind='stable')` and `np.lexsort` ([208](https://github.com/sofeikov/hotkernels/issues/208)), and sorting short rows, which the trace found in both applications ([209](https://github.com/sofeikov/hotkernels/issues/209)) |

Tried and not kept, in `kernels/argsort_f64/arm64/attempts.md`: the scatter loop of a pass in assembly, which tied the compiler's (1.00x to 1.03x), and ranking the sign and exponent bits of a float to narrow the window, which made data of one sign 5% to 19% slower for a gain of 5% to 11% on some sizes of data of both.

Not built: a sort for 17 to 255 elements. The kernel sorts 16 or fewer by insertion and is 16 times faster than a NumPy call there, but the binding does not take arrays under 256, and between the two sizes the kernel has nothing NumPy's insertion sort lacks.

## Stable sorts that reach no `argsort`

[Issue 208](https://github.com/sofeikov/hotkernels/issues/208), built after the kernels: two stable sorts of the same keys that never call `ndarray.argsort`, served by the same kernels. Neither showed in the applications' profiles; both are what the kernels serve next. The issue measured NumPy at 113 ms for `np.sort(x, kind='stable')` of a million float64 and 275 ms for `np.lexsort((x, y))` of a million float64 and int64 keys.

### A stable sort of values

`np.sort(x, kind='stable')` copies `x` (`asanyarray(a).copy(order="K")`) and calls the copy's `sort` method; `x.sort(kind='stable')` is that method on `x` itself. Both end in NumPy's timsort of the values.

A sort of values needs no index, but the index is the simple way to be exact. Equal keys stand for different bits in two cases, `-0.0` and `+0.0`, and NaNs of different signs and payloads, and a stable sort leaves each such group in its original order. So the binding does not turn sorted keys back into elements. It sorts the keys' indices with the kernel, as for `np.argsort`, and moves each element, as its own 64 bits, from its copy of the array to the place the indices give it: `out[k] = copy[order[k]]`. NumPy's answer is the elements in the stable order; the stable order has one right answer, which the kernel returns ([Keys](#keys)); so the result is NumPy's bit for bit, zeros and NaNs included, without a test for either. The other way the issue named, sorting the keys alone after checking that the array holds one zero and one NaN pattern, would save the indices' memory traffic but needs a second sort of the keys or a check that is itself a pass over the array, and is exact only for the arrays it accepts.

The hooks are the two the short-row sorts added ([short-row-sort-design.md](short-row-sort-design.md#which-hooks)), extended for one dimension rather than joined by others:

- **The function hook of `np.sort`** takes a plain one-dimensional array of float64, int64 or uint64 in native byte order, of any step, with at least `HK_SORT_STABLE_MIN_N` elements (128 on ARM64, 256 on x86-64) and the stable arguments of the `argsort` ([The hook](#the-hook)): `kind` `'stable'` or `'mergesort'`, or `stable=True`; `axis` absent, -1 or 0; no `order` or `descending`. It makes the result array itself, with the argument's type descriptor, as NumPy's copy would have it, and so saves NumPy's copy and its Python wrapper. The array is looked at for order as the `argsort` looks ([Input that is already in order](#input-that-is-already-in-order)): one in order is copied as it is, one in strictly descending order (no two elements equal) is copied reversed, and one nearly in order is copied and sorted by NumPy's own `PyArray_Sort`, which the method would have called, and counted as left to NumPy; the look is not made twice.
- **The method hook of `sort`** sorts in place, on the same conditions, an array that is writeable and whose step is at least an element in magnitude; a step of zero or of less than an element, which `np.lib.stride_tricks` can make writeable, is NumPy's. An array in order is left as it is; one nearly in order is NumPy's. It also serves what the function hook passes on: `np.sort(m, axis=None, kind='stable')`, which NumPy flattens into a copy, and `np.sort(a=x, kind='stable')`, which the function hook does not read.
- **Both test the length before they read an argument.** A short array of the default kind is the commonest `np.sort`, and the first build, which bound the arguments first, cost it 7% at 16 elements (40 ns); testing the length first leaves it within 2%.
- **Counting.** The calls are the `argsort` kernels', counted apart as `sort_stable_f64`, `sort_stable_i64` and `sort_stable_u64` under the operation `sort`. `report()` shows them as rows `np.sort, stable`, with the kernel's implementation and result, and does not count them among the kernels (`served_by` in `hooks.KernelInfo`).

The memory is the `argsort`'s: four words per element, the copy and the kernel's output, freed before the call returns.

The threshold is the `argsort`'s. From Python (load average about 14), int64 of the whole range took the kernel 1.5 times NumPy's time at 64 and 96 elements, 0.89x at 128, level at 160, 1.11x faster at 192 and 1.4x at 256; float64 was faster from 64 elements (1.36x). That was on one array sorted over and over; on a pool of arrays the limit is 128 on ARM64 ([The limit on a pool](#the-limit-on-a-pool)).

### `np.lexsort`

`np.lexsort(keys)` is NumPy's C code (`PyArray_LexSort`). It sorts by each key in turn, the first key first and the last, the primary one, last, each time through the element type's argsort function for the stable kind, `PyArray_ArrFuncs.argsort[NPY_STABLESORT]`, which it reads from the type's table on every NumPy the package supports. It calls the function as `argsort(v, tosort, n, array)`: `v` the key's `n` elements, contiguous, aligned and in native byte order (a key that is not is copied, and swapped, into a buffer first); `tosort` an array of `n` indices, `0, 1, 2, ...` for the first key and, for each later key, the order the keys before it left. The function sorts `tosort` stably by `v[tosort[k]]`. A key of two or more dimensions is sorted one run along the axis at a time, a call per run. NumPy releases the interpreter lock around all of it for these types.

The hook is a type-slot hook, as `argmax` has, on that entry of float64, `long`, `unsigned long`, `long long` and `unsigned long long`: five hooks, `slot.argsort.f64`, `.i64`, `.u64`, `.longlong` and `.ulonglong`, since C's `long` and `long long` are two NumPy types with a table each. For a call of at least `LEXSORT_MIN_N` elements (128 on ARM64, 256 on x86-64) the slot:

1. gathers the keys in the order of `tosort` into its own memory, `g[k] = v[tosort[k]]`, noting whether `tosort` is `0, 1, 2, ...`;
2. looks at the order of `g` as the `argsort` does: in order, `tosort` stays as it is; strictly descending, it is reversed; nearly in order, the call goes to NumPy's own function with `tosort` untouched, counted as left to NumPy;
3. otherwise runs the kernel on `g`, and writes `tosort[k] = tosort_before[p[k]]`, where `p` is the kernel's answer and `tosort_before` a copy of the indices as they came, kept in the place the gathered keys held. For the first key `tosort_before[i]` is `i`, and `p` is written as it is.

The stable sort of the indices `tosort` by the keys they point at is the stable argsort of the gathered keys `g`, read back through `tosort`: both put `tosort[j]` before `tosort[k]` exactly when `g[j] < g[k]`, or `g[j] == g[k]` and `j < k`. NumPy's function compares with the same order the kernel's keys encode (`a < b`, with NaN after every number and equal to every NaN), and a stable sort has one answer, so each key's indices, and so the whole result, are NumPy's. This holds whatever `tosort` holds, not only for the permutations `np.lexsort` passes, as long as each index is below `n`, which NumPy's own function assumes too.

The slot runs without the interpreter lock and touches no Python object; the gather is the copy the kernel needs anyway, so a thread writing a key meanwhile cannot send the kernel outside its buffers. A key is counted once per call of the slot, under `lexsort_f64`, `lexsort_i64` or `lexsort_u64` and the operation `lexsort`: `np.lexsort((x, y))` counts twice. That is the one call not counted as written. Counting it once would need a function hook on `np.lexsort` to mark the call, as the `argmax` method does for its slot ([argmax-rows-design.md](argmax-rows-design.md#counting)), for no gain in what the report says about speed.

On NumPy 2.3, the oldest the package installs on, the same entry is also where `PyArray_ArgSort` sorts, so there the slot takes the stable argsorts the method hook leaves (along the first axis of a matrix, for example) and counts them under `lexsort`. Its answer is the same stable sort, so the result is NumPy's there too. On 2.4 and later `np.argsort` and `np.sort` sort through method objects of NumPy's own (`NPY_DT_SLOTS(dtype)->argsort_meth`) and never reach the slot.

The threshold, measured as above: `np.lexsort((x,))` of float64 took the kernel up to 1.6 times NumPy's time below 128 elements, was level at 192 and 1.4x faster at 256. On a pool of arrays the limit is 128 on ARM64 ([The limit on a pool](#the-limit-on-a-pool)).

### Tests

`delivery check` has 28,190 cases for `sort` (the short rows' and these; 17,314 taken) and 4,966 for `lexsort` (2,401 taken), all bit for bit, and the whole check, 626,568 cases, passes:

- **Values.** Every value class of the judge at every size of the sweep, for float64, int64 and uint64, through `np.sort(x, kind='stable')` and `x.sort(kind='stable')`, and through `np.lexsort((x,))` and `np.lexsort((x, t))` with `t` a key of five values, so that the second key's indices arrive out of order. Signalling and negative NaNs for float64.
- **Order.** The `argsort`'s cases either side of the look (sorted, strictly descending, descending with ties, a few values, eight and nine falls or rises, shuffled stretches at either end), for each element type and each of the three calls. For `np.lexsort`, a second key that the first leaves in order, in strictly descending order, and with one, eight and nine neighbours swapped, which sends it to NumPy's function with indices out of order.
- **Zeros and NaNs.** Shuffled float64 of a few values, zeros of both signs and NaNs of four bit patterns; sorted float64 whose zeros have both signs in no order and whose last eighth is NaNs of four patterns (answered as they are, without a sort); a descending array with `0.0` then `-0.0`, which is not strictly descending and goes to NumPy. As a key of `np.lexsort`, first and second.
- **Spellings and layouts.** Every spelling of the stable kinds, and the default kind, `'quicksort'`, `'heapsort'`, `'Stable'`, `'m'`, `stable=False`, `kind` with `stable`, `order=`, `descending=`, an `np.int64` axis and axis 1, which must stay NumPy's; strided, reversed, misaligned, read-only (`np.sort` takes it, `x.sort` must not), byte-swapped, subclass, masked array, memory map, list, zero-dimensional and two-column layouts (which the short-row loops take); a step of zero in place; `long long` and `unsigned long long`; datetimes, whose NaT is not the integer kernel's; float32, int32, uint8 and bool. For `np.lexsort`, every layout of both keys, every pair of key types among seven, keys of two dimensions along either axis and a matrix whose rows are the keys, and keys of 0, 1, 2, 255 and 256 elements.

Two rules were broken on purpose. With the gather of `np.sort` writing `+0.0` for every `-0.0`, `install()` refused the function hook of `np.sort` (its probe holds zeros of both signs), and with the hook applied by hand, past that test, the sorted arrays holding both zeros differed from NumPy's. With `np.lexsort`'s indices read back as if every key were the first, `install()` refused all five slot hooks and `delivery check` failed 2,383 of the `lexsort` cases.

### Measured

`uv run delivery time --only sort` and `--only lexsort` on the Apple M1 Pro, NumPy 2.5.5, while other work ran (load average 7.3 to 8.6), so the ratios are what to read:

| Statement | Data | 4,096 elements | 1,048,576 |
|---|---|---|---|
| `np.sort(x, kind='stable')` | float64, normal | 6.76x | 9.82x (121 ms to 12.3 ms) |
| `np.sort(x, kind='stable')` | int64, the whole range | 4.18x | 5.31x (57.9 ms to 10.9 ms) |
| `np.sort(x, kind='stable')` | uint64, the whole range | 4.25x | 5.03x |
| `x.copy().sort(kind='stable')` | float64, normal | 6.63x | 9.26x |
| `np.lexsort((x,))` | float64, normal | 6.16x | 12.6x (135 ms to 10.7 ms) |
| `np.lexsort((x, y))` | float64, then int64 of ten values | 7.74x | 23.8x (354 ms to 14.9 ms) |
| `np.sort(x, kind='stable')` | float64, nearly sorted: left to NumPy | 1.1% slower | 3.3% slower |
| `np.sort(x)` | float64, the default kind: left to NumPy | level | level |

At 16 elements every statement is NumPy's and within 2% of it. NumPy's stable sort of int64 values takes half the time of its float64 one, so the gain there is smaller. A stable `np.sort` of a million float64 takes 12.3 ms where the `argsort` took 9.6 ms ([Status](#status)): most of the difference is the move of the elements through the indices, reads in random order over 8 MB. `np.lexsort((x, y))` gains most, because NumPy's second key is a timsort of indices through an index array, and the kernel's is a gather and a radix sort.

On NumPy 2.3.0, where the slot also serves stable argsorts, the `sort`, `lexsort` and `argsort` cases of `delivery check` pass as well (`uv run --with numpy==2.3.0 delivery check --only lexsort`, and the same for the other two).

Not done: x86-64 timings. The code is the same C and is built and checked there by continuous integration.

## The limit on a pool

The limits above, `ARGSORT_MIN_N`, `HK_SORT_STABLE_MIN_N` and `LEXSORT_MIN_N`, and the default kind's `ARGSORT_DEFAULT_MIN_N`, were set from Python on one array sorted over and over, where the branch predictor learns NumPy's timsort and quicksort of that array ([pool-timing-design.md](pool-timing-design.md), [issue 464](https://github.com/sofeikov/hotkernels/issues/464)). Timed again on a pool of 1,024 arrays of the same kind, each call on the next, with the limits lowered to 16 in a build made for the measurement (Apple M1 Pro, load average 5 to 25), how many times faster the kernel is than NumPy:

| Call | Data | 64 | 96 | 128 | 160 | 192 | 256 | 384 |
|---|---|---|---|---|---|---|---|---|
| `np.argsort(x, kind='stable')` | float64, normal | 0.89x | 1.03x | 1.28x | 1.53x | 1.73x | 2.04x | 2.60x |
| | int64, the whole range | 0.80x | 0.97x | 1.16x | 1.42x | 1.57x | 1.90x | 2.43x |
| | uint64, the whole range | 0.80x | 0.97x | 1.17x | 1.44x | 1.56x | 1.93x | 2.49x |
| | int64, ten values | 1.89x | 2.00x | 2.51x | 3.09x | 3.47x | 4.22x | 5.67x |
| `np.argsort(x)`, the default kind | float64, normal | 0.87x | 0.96x | 1.16x | 1.32x | 1.47x | 1.68x | 2.05x |
| | int64, the whole range | 0.84x | 0.98x | 1.17x | 1.35x | 1.53x | 1.79x | 2.18x |
| | int64, unique ids | 2.16x | 2.12x | 2.57x | 2.89x | 3.31x | 4.00x | 4.41x |
| `np.sort(x, kind='stable')` | float64, normal | 1.32x | 1.37x | 1.73x | 1.86x | 2.18x | 2.70x | 3.11x |
| | int64, the whole range | 0.82x | 0.93x | 1.12x | 1.30x | 1.44x | 1.72x | 2.09x |
| `np.lexsort((x,))` | float64, normal | 0.79x | 0.95x | 1.22x | 1.47x | 1.67x | 2.03x | 2.55x |
| `np.lexsort((x, y))` | float64, then int64 of ten values | 1.03x | 1.23x | 1.56x | 1.94x | 2.19x | 2.65x | 3.38x |

The same statements on one array, as the limits were first measured:

| Call | Data | 64 | 96 | 128 | 160 | 192 | 256 | 384 |
|---|---|---|---|---|---|---|---|---|
| `np.argsort(x, kind='stable')` | float64, normal | 0.74x | 0.77x | 0.99x | 0.96x | 1.21x | 1.46x | 1.60x |
| | int64, the whole range | 0.63x | 0.74x | 0.86x | 1.05x | 1.18x | 1.50x | 1.88x |
| `np.argsort(x)`, the default kind | float64, normal | 0.44x | 0.39x | 0.42x | 0.42x | 0.46x | 0.48x | 0.53x |
| `np.sort(x, kind='stable')` | int64, the whole range | 0.69x | 0.69x | 0.83x | 0.95x | 1.10x | 1.43x | 1.68x |
| `np.lexsort((x,))` | float64, normal | 0.62x | 0.68x | 0.92x | 0.88x | 1.10x | 1.43x | 1.50x |

So on ARM64 all four limits are 128: every kind of data measured is at least 1.12x faster there, and at 96, the size below, the worst is 0.93x. The kernel's own time is the same on one array and on a pool (its passes do not branch on the keys); NumPy's is not. x86-64 keeps 256 for the stable sorts: it was not measured ([pool-timing-design.md](pool-timing-design.md#other-platforms)). Its default kind is NumPy's at every size ([argsort-default-design.md](argsort-default-design.md#other-platforms)).

## Times: `datetime64` and `timedelta64`

[Issue 465](https://github.com/sofeikov/hotkernels/issues/465), built after the default kind: `np.argsort` of one-dimensional `datetime64` and `timedelta64` arrays, of any unit, NaT included, for the stable kinds and, on ARM64, for the default kind, which on x86-64 is NumPy's for every element type ([argsort-default-design.md](argsort-default-design.md#other-platforms)). pandas' `sort_values` on a time column calls `argsort(kind="quicksort")` on its `datetime64` values; in `pandas_sales` that sort was 2.5% of the native profile ([issue 207's comments](https://github.com/sofeikov/hotkernels/issues/207)).

### The key

A time is an int64 count of its unit, and two times order as their counts do, with one exception: NaT, whose bits are the int64 minimum, sorts after every time, and NumPy holds two NaTs equal. The int64 kernel would put NaT first, so it serves times on a key:

**The time less one, wrapping**, read as int64. For every time from the int64 minimum plus one to the maximum it is the time less one, from the minimum to the maximum less one, in the same order. NaT, the minimum, wraps to the maximum, after all of them.

| Time | Its bits, as int64 | Key | Key given to the kernel |
|---|---|---|---|
| NaT | -2^63 | 2^63 - 1 | The largest time's key plus one |
| The earliest time | -2^63 + 1 | -2^63 | -2^63 |
| Zero | 0 | -1 | -1 |
| The latest time | 2^63 - 1 | 2^63 - 2 | 2^63 - 2 |

The map is one to one, so two keys are equal exactly when the times are, NaT with NaT, and one key is less than another exactly when NumPy sorts its time first. The look at order and the tests for ties use these keys.

**The kernel is given NaT one above the largest time.** It sorts only the bits in which its keys differ ([The sort](#the-sort)), and a key of 2^63 - 1 among the times of a column differs from them in their highest bits too: with it, one NaT among a million `datetime64[ns]` of a year made the stable sort take 9.59 ms where the same times without a NaT took 7.10, and with the key above the largest time it takes 7.53 ms, as without (the first two figures from one run, the third from the run of the table below). So when the binding turns its copy into keys it also finds the largest time's key, and if there was a NaT gives every NaT that key plus one, which cannot wrap, since the largest time's key is at most 2^63 - 2. It is above every time's key of the array and the same for every NaT, so the keys are still one to one with the array's times and in their order. That is all [Keys](#keys) asks of a key: the int64 kernel's stable sort of the keys is NumPy's stable sort of the times, NaTs in the order they came, and where no two times are equal it is the only sorted order, NumPy's quicksort's included ([argsort-default-design.md](argsort-default-design.md#why-the-answer-is-numpys)).

The issue named two other ways. **NaT to the int64 maximum**, every other time as it is, needs a test that the maximum is not a time of the array, and another way for an array where it is; the subtraction moves every time by one and needs neither. **A fourth kernel**, with its own spec, reference and log, would sort the same keys after the same subtraction; the judge has nothing to add to a key the binding computes in one pass. Keys for the uint64 kernel, the time plus 2^63 - 1, would do as well; int64 was chosen because the times' bits are int64 and the probe and the counters say so.

### Where it is applied

- **The look at order** compares the keys of neighbours as it goes, on the times where they lie: a contiguous array is looked at without a copy, as int64 is. A sorted array whose NaTs are at the end is answered `0, 1, 2, ...`. One whose NaT is first, sorted as int64 but one fall from sorted as times, is nearly in order and NumPy's; one in strictly descending order with NaT first is answered in reverse.
- **The kernel** sorts the binding's copy, which is turned into keys in place just before: one subtraction and one maximum per element, and where there is a NaT a second pass that gives it its key.
- **The tests for ties** of the default kind compare bits: the sample the times' own, the test after the sort the keys'. Either is one to one with the times, so two NaTs are a tie, and an array with more than one NaT is NumPy's.

Nothing else changes: the same spellings, layouts and limits as int64, the default kind on ARM64 only, one dimension in native byte order and of any step, from 128 elements on ARM64 and 256 on x86-64 ([The limit on a pool](#the-limit-on-a-pool)), and under the default kind an array nearly in order whose stray elements belong far away taken on ARM64 from 4,096 as for int64 ([argsort-default-design.md](argsort-default-design.md#input-nearly-in-order)). `np.sort` and `np.lexsort` of times stay NumPy's, as do `argsort(axis=1)` of a matrix of times. `report()` counts the calls on rows of their own, `np.argsort, stable` and `np.argsort` for `datetime64` and for `timedelta64`, served by `argsort_i64`; the column of element types is three characters wider for them.

### The limit

NumPy sorts times as fast as int64, so the int64 limits hold and there is no limit of their own. From Python, each call on another array of a pool, the minimum of five rounds (load average 3 to 8), `np.argsort` of the same random int64 as int64, `datetime64[s]` and `timedelta64[ns]`:

| Elements | Default kind | Stable |
|---|---|---|
| 128 | 3.9, 3.9, 4.0 µs | 3.3, 3.4, 3.4 µs |
| 256 | 6.6, 7.4, 7.2 µs | 6.6, 7.3, 7.2 µs |
| 1,024 | 31.4, 33.8, 34.0 µs | 32.3, 36.4, 36.4 µs |
| 65,536 | 3.31, 3.54, 3.55 ms | 4.11, 4.66, 4.66 ms |
| 1,048,576 | 68.9, 73.7, 74.3 ms | 155, 148, 149 ms |

### Times, measured

From Python, each call on another array of a pool (as many arrays as fit in 64 MB, up to 256), the minimum of nine rounds alternating NumPy and hotkernels, load average 8 at the start and 21 to 45 at the end. The times are distinct times of a year, shuffled, in nanoseconds or seconds; "int64, the same times" is the `datetime64[ns]` row's array as int64, for the cost of the keys.

Stable kind, `np.argsort(x, kind="stable")`:

| Data | 256 | 1,024 | 4,096 | 65,536 | 1,048,576 |
|---|---|---|---|---|---|
| `datetime64[ns]`, no NaT | 2.09x | 4.24x | 6.83x | 11.7x | 19.2x (148 ms to 7.72 ms) |
| `datetime64[ns]`, one NaT | 2.07x | 4.18x | 6.66x | 11.5x | 18.2x (137 ms to 7.53 ms) |
| `datetime64[ns]`, one NaT in a hundred | 2.04x | 4.16x | 6.59x | 11.6x | 17.1x |
| `timedelta64[s]`, no NaT | 2.97x | 6.10x | 9.94x | 18.1x | 24.1x (121 ms to 5.01 ms) |
| `timedelta64[s]`, one NaT | 2.95x | 6.04x | 9.71x | 17.4x | 24.5x |
| int64, the same times | 2.11x | 4.36x | 6.98x | 12.3x | 20.1x (129 ms to 6.44 ms) |

Default kind, `np.argsort(x)`:

| Data | 256 | 1,024 | 4,096 | 65,536 | 1,048,576 |
|---|---|---|---|---|---|
| `datetime64[ns]`, no NaT | 1.90x | 3.51x | 5.40x | 7.92x | 8.52x (77.9 ms to 9.15 ms) |
| `datetime64[ns]`, one NaT | 1.89x | 3.41x | 5.36x | 7.87x | 8.48x |
| `timedelta64[s]`, one NaT: at a million, seconds of a year repeat, and the call is NumPy's | 2.67x | 4.72x | 7.63x | 6.75x | 0.94x |
| `datetime64[s]`, sorted, NaT last: answered without a sort; at a million, NumPy's for the same reason | 1.44x | 2.02x | 3.99x | 5.22x | 0.98x |
| `datetime64[ns]`, one NaT in a hundred: NumPy's, the NaTs found by the sample | 0.93x | 0.96x | 0.99x | 1.00x | 1.00x |
| int64, the same times | 1.98x | 3.61x | 5.98x | 8.75x | 9.25x (75.2 ms to 8.13 ms) |

The keys cost the times about a tenth against int64 at the larger sizes (7.72 ms against 6.44 ms stable, 9.15 against 8.13 default, at a million); NumPy sorts times slower than int64 by about as much, so the ratios are close to int64's. A tie found after the sort costs the sort's time, as for int64 ([argsort-default-design.md](argsort-default-design.md#measured)).

x86-64 was not measured. The code is the same C, built and checked there by continuous integration. There the default kind is NumPy's for times as for every type, and the stable kinds are the kernel's; NumPy's sorts are faster there ([argsort-default-design.md](argsort-default-design.md#other-platforms)), so the gain will be smaller.

### Tests

`delivery check` has 1,364 cases of times among the `argsort`'s 31,984, all bit for bit, and the whole check, 706,580 cases, passes; 144 of the times' cases, the default kind's arrays nearly in order, came with [issue 466](https://github.com/sofeikov/hotkernels/issues/466). Thirteen arrays, each for both kinds: distinct times; NaT first; NaT last; five NaTs; NaT beside the latest time, the int64 maximum, which is the key NaT is given, with the earliest time, the int64 minimum plus one, among them too; the latest and earliest times without NaT; the latest time twice with a NaT; every element NaT; sorted with one NaT last and with five; sorted with NaT first, which is one fall from sorted as times and so NumPy's; strictly descending with NaT first, answered in reverse; descending with NaT last, NumPy's. Each at 1,000 elements for every unit of both types, from years to attoseconds, and at the limit and one below it (127 and 128 on ARM64, 255 and 256 on x86-64), 1,024, 1,025 and 100,003 elements for nanoseconds and seconds. Then other spellings and layouts: `np.argsort(x, kind='mergesort')`, `stable=True`, `kind='quicksort'`, a reversed view and one with a step, all taken; `kind='heapsort'`, `descending=`, `axis=None`, a matrix along either axis and the byte-swapped type, all NumPy's.

The subtraction was left out on purpose once: `install()` refused the hook, because its probes sort `datetime64` and `timedelta64` with NaTs among the times, and every case of times the kernel should take failed as not taken.

## Documents that change

`README.md` (the count of kernels, the table of speeds), `hotkernels/README.md`, `docsite/pages/start.md`, the hook table in `docs/delivery-design.md`, `docs/kernel-findings.md`, `docs/judge-design.md` and `kernels/README.md` (the spec format), `docs/survey-design.md` where it lists the candidates, and the applications findings where they say no kernel sorts.
