# The default kind of `np.argsort`: sort stably, then look for ties

This answers [issue 207](https://github.com/sofeikov/hotkernels/issues/207) with the first of its options, which the maintainer chose: serve `np.argsort(x)` of the default kind by the stable `argsort` kernels, verify that no two elements were equal, and give the call to NumPy if two were. It was written with the code, in the same pull request; [What changed in the building](#what-changed-in-the-building) says where the building departed from the first plan. It decides nothing about [issue 272](https://github.com/sofeikov/hotkernels/issues/272), the policy for results NumPy does not pin down: what this serves is NumPy's answer bit for bit, by construction.

Every figure is ARM64's, measured on an Apple M1 Pro with NumPy 2.5.5 while other work ran on the machine (load averages are given with each table), so the ratios are what to read, except in [Other platforms](#other-platforms): on x86-64 the call is left to NumPy, which sorts it faster there.

## Summary

- **NumPy's default kind is slow on 64-bit keys on ARM64, and it is the common call.** `np.argsort(x)` of a million float64 takes NumPy about 92 ms; ARM64 NumPy has no vector argsort, and its introsort is branchy. pandas calls `argsort(kind="quicksort")`, the same sort, in `sort_values`, `rank`, `nlargest` and the sort of group keys: 13% of a run of the second applications study's `pandas_sales` ([issue 207's comments](https://github.com/sofeikov/hotkernels/issues/207)).
- **Where no two elements are equal, every correct sort gives the same answer,** so the stable sort's answer is NumPy's quicksort's. Equal means NumPy's equal: neither sorts before the other, so -0.0 and 0.0 are equal, and so are any two NaNs. See [Why the answer is NumPy's](#why-the-answer-is-numpys).
- **Ties are looked for twice.** Before the sort, 1,024 elements spread over the array are hashed into a small table, which finds a repeat in data of few values for about a microsecond. After the sort, each element of the sorted order is compared with the next, where equal elements lie side by side. A tie found either way sends the call to NumPy.
- **What it gives,** from Python, each call on another array: 1.7x to 4.1x faster than NumPy at 256 elements, 4.8x to 12x at 4,096 and 7.2x to 7.7x at a million (92 ms to 12.6 ms for float64). The test after the sort costs a fifth to a third of the sort at a million elements; without it the gain there would be 8.9x to 9.7x.
- **What a tie costs.** Data of few values is found by the sample and runs level with NumPy, within 8%. Ties the sample misses, such as one late tie among unique keys or every value held twice in a large array, pay the stable sort and the test before NumPy sorts: 10% to 21% slower than NumPy.
- **On x86-64 the call stays NumPy's.** There NumPy sorts with x86-simd-sort, which is faster than the kernel on float64 at every size, and a tie found after the sort costs up to twice NumPy's time; see [Other platforms](#other-platforms).
- **Spellings taken:** `x.argsort()` and `np.argsort(x)` with no `kind` or `kind=None`, with `stable` absent, None or False; and `kind="quicksort"`, the name pandas passes, with `stable` absent or None. The same element types, layouts and limit as the stable kinds: one-dimensional float64, int64 or uint64, any step, from 128 elements (the stable kinds' limit on ARM64, [sort-design.md](sort-design.md#the-limit-on-a-pool)), and since [issue 465](https://github.com/sofeikov/hotkernels/issues/465) datetime64 and timedelta64, two NaTs counting as a tie ([sort-design.md](sort-design.md#times-datetime64-and-timedelta64)). `report()` counts them on rows of their own, `np.argsort` for each of float64, int64 and uint64, served by the `argsort` kernels.

## Why the answer is NumPy's

NumPy sorts float64 by `a < b || (b != b && a == a)`: by value, with every NaN after every number. Two elements are equal to its sort when neither is less than the other. That is a strict weak order, and NumPy's quicksort, whatever its partitioning, returns a permutation under which the elements are in order. Where no two elements are equal the order is total: exactly one permutation puts them in order, and every correct sort returns it. The stable kernel is a correct sort of the same order (its keys order as NumPy orders the elements, and give equal keys to equal elements: [sort-design.md](sort-design.md#keys)), so its answer is that permutation.

Where two elements are equal, NumPy's answer is whichever of their orders its partitioning leaves, and only NumPy's code reproduces it. So such a call is NumPy's. The tests compare keys: the kernel's own for float64 (`sort_key` in `kernels/argsort_f64/naive.c`, repeated as `tie_key_f64` in `sort_stable.c`) and the bits for the integers, whose equal elements have equal bits. Keys are equal exactly when NumPy's sort calls the elements equal:

| Elements | Equal to NumPy's sort | Keys |
|---|---|---|
| Two numbers of the same value | Yes | The same |
| -0.0 and 0.0 | Yes: neither is less | Both 2^63 |
| Two NaNs, of any sign and payload | Yes: neither is less | Both 2^64 - 1 |
| A NaN and +inf | No: the number sorts first | Different |

## The tests for ties

### After the sort

In sorted order equal elements are neighbours. The binding reads the elements through the kernel's indices, from the copy the kernel sorted, and compares each one's key with the one before it: one gather per element, in blocks of 256 compares without a branch, so that the loads of a block are independent of each other and run together. A block with a tie ends the search. The test runs with the interpreter lock released, as the sort does, and on the binding's copy, which no other thread can write.

It costs a fifth to a third of the sort's time at a million elements, because the gather reads 8 MB in random order (table below), and about a tenth at 65,536. It is what makes the result exact, so it runs on every call the kernel sorts.

### Before the sort

The test after the sort comes after the sort's time is spent, and an array of few values, the commonest kind of tied data, would pay that before NumPy sorts it: 8% to 36% slower than NumPy without the sample (table below). So the binding looks first at a sample: HK_TIE_SAMPLE, 1,024, elements an equal step apart from the first (every element of an array of up to 1,024), hashed into a table of twice as many slots. A key found in its slot is a tie, and the call is NumPy's before the sort and before the look at order, which on data of few values costs more than the sample.

A sample of s elements from data of d equally common values holds a repeat with a probability of about 1 - exp(-s² / 2d): almost certainly for d up to about 100,000 at s = 1,024, and seldom for data in which each value is held by two elements of a million. Those are found after the sort.

The table is written without a branch: each sampled key is compared with what its slot holds and then put there. A slot keeps only the last key hashed to it, so a tie can hide behind a third key that shares its slot. Such a miss costs time, not correctness: the test after the sort decides. Slots start as all ones, which is both the key of every NaN and the bits of int64 -1, so an all-ones key is counted apart, and two of them are a tie.

### Input already in order

The stable kinds look at the order of an array before they sort it ([sort-design.md](sort-design.md#input-that-is-already-in-order)), and the default kind does too, after the sample:

- **An array with no element below the one before it** is answered `0, 1, 2, ...` by the stable kinds. For the default kind that answer is NumPy's only without ties, and in such an array ties are neighbours where they lie: one pass over the array decides it.
- **An array in strictly descending order** has no ties, and the answer is its elements in reverse.
- **An array nearly in order** is NumPy's, as for the stable kinds, unless on ARM64 it has 4,096 elements or more and some of its stray elements belong far from where they are: see [Input nearly in order](#input-nearly-in-order).

### Input nearly in order

The stable kinds leave an array nearly in order to NumPy, whose timsort finds its runs and merges them: at most eight elements out of order, or one run that leaves out fewer than one element in 32 ([sort-design.md](sort-design.md#input-that-is-already-in-order)). The default kind's NumPy sort is a quicksort, not a timsort, and it is quick on some such arrays and slow on others. [Issue 466](https://github.com/sofeikov/hotkernels/issues/466) asked where the kernel beats it.

Measured from Python on the Apple M1 Pro, each call on another array of the same kind (a pool of up to 1,024 arrays, as many as fit in 64 MB), in a build that sent every array nearly in order to the kernel. NumPy's time over the kernel's, so above 1 the kernel is faster:

| Data | 256 | 1,024 | 4,096 | 16,384 | 65,536 | 262,144 | 1,048,576 |
|---|---|---|---|---|---|---|---|
| float64, sorted, the last hundredth random | 0.46x | 0.87x | 1.36x | 1.45x | 1.55x | 1.72x | 1.72x (20.3 ms to 11.8 ms) |
| float64, sorted, the first hundredth random | 0.48x | 0.88x | 1.39x | 1.44x | 1.50x | 1.67x | 1.85x |
| float64, descending, the last hundredth random | 0.48x | 0.87x | 1.47x | 1.56x | 1.63x | 1.81x | 1.78x |
| float64, sorted, the first and last two-hundredths random | 0.56x | 0.83x | 1.42x | 1.48x | 1.52x | 1.51x | 1.71x |
| int64, increasing, the last hundredth random | 0.90x | 1.56x | 2.58x | 2.35x | 2.59x | 2.80x | 2.55x |
| uint64, increasing, the last hundredth random | 0.56x | 1.09x | 1.59x | 1.58x | 1.78x | 1.79x | 1.66x |
| float64, sorted, four pairs swapped | 0.34x | 0.34x | 0.49x | 0.53x | 0.60x | 0.67x | 0.73x |
| float64, sorted, the last hundredth shuffled among itself | 0.49x | 0.35x | 0.50x | 0.55x | 0.63x | 0.67x | 0.73x (8.90 ms to 12.2 ms) |
| uint64, increasing, the last hundredth shuffled among itself | 0.60x | 0.45x | 0.59x | 0.63x | 0.77x | 0.82x | 0.71x |
| int64, increasing, four pairs swapped | 0.69x | 0.62x | 0.88x | 0.94x | 1.10x | 1.22x | 1.13x |
| int64, increasing, the last hundredth shuffled among itself | 0.89x | 0.67x | 0.90x | 0.93x | 1.17x | 1.34x | 1.24x |

The kernel's time hardly depends on the shape: about 12 ms at a million float64 whatever is out of place. NumPy's does. Where the stray elements belong near where they are, a few swapped pairs or a tail shuffled among itself, NumPy is quick; where they belong far away, a tail of random values that land all over the sorted part, it takes more than twice as long, 20 ms against 8.9 ms at a million. A likely reading, not measured further: its quicksort picks the median of three elements as its pivot, close to the true median on such an array, and its partitions find little to move while the strays stay near their place, but must carry each far stray across the array at every level.

So the two kinds of array are told apart by one question: **does an element outside the long run belong past the run's middle element?** That is, an element before the run that sorts after the middle one, or one after the run that sorts before it (the other way round for a descending run). The look at order already finds the long run ([sort-design.md](sort-design.md#input-that-is-already-in-order)); it now returns where the run starts and ends, and one pass over the elements outside it, at most one in 32, answers the question without a branch on their values. An array found nearly in order by its few falls, with no long run, has no elements outside a run and is never spread: such an array is NumPy's at every size, which the rows of swapped pairs support.

**The rule.** On ARM64 an array nearly in order whose stray elements are spread, of at least 4,096 elements (`ARGSORT_DEFAULT_SPREAD_MIN_N` in `hook_method.c`), goes to the kernel, with the tests for ties as any other: the sample before the sort and the sorted order after it. Below 4,096 the float64 shapes are 0.83x to 0.88x at 1,024 elements, and the kernel loses there; the integer shapes would gain from 1,024 but the limit is one for all three types. Arrays nearly in order whose stray elements are not spread stay NumPy's at every size, though on int64 the kernel is 1.10x to 1.34x faster from 65,536 elements: float64 and uint64 of the same shapes lose at every size, and a rule for one type and one range was not worth its cases. `datetime64` and `timedelta64`, served by the int64 kernel since [issue 465](https://github.com/sofeikov/hotkernels/issues/465), follow the same rule: their look at order and the pass over the stray elements compare the times' keys, NaT last; they were not timed apart from int64, whose figures NumPy's times follow ([sort-design.md](sort-design.md#the-limit)). On x86-64 the default kind is NumPy's at every size, so the rule never applies there.

**What the arrays left to NumPy pay.** The sample, the look at order and now the pass over the elements outside the run, at most one in 32, before NumPy sorts. On the sorted float64 whose last hundredth is shuffled among itself, a pool, alternating rounds at a load average of about 50: 24.1 µs against NumPy's 21.9 µs at 4,096 elements (10% slower, about a microsecond of it the sample) and 8.92 ms against 8.81 ms at a million (1.2%).

The stable kinds are unchanged: NumPy's timsort is quick on every array nearly in order. x86-64 is unchanged too: the default kind is NumPy's there at every size ([Other platforms](#other-platforms)), and `ARGSORT_DEFAULT_SPREAD_MIN_N` is the largest `npy_intp`.

`delivery check` has cases for it (`_argsort_spread_cases` in `delivery/cases.py`): sorted and descending arrays of 4,095, 4,096 and 100,003 elements with a stretch of strays at the start or the end, drawn from the whole range, or holding one element just past the run's middle or just short of it, for each element type and for `datetime64` and `timedelta64` in nanoseconds and seconds, whose look compares the times' keys ([sort-design.md](sort-design.md#times-datetime64-and-timedelta64)), each expecting the kernel only when the strays are far and the array has 4,096 elements or more on ARM64. `delivery time` times the spread shape among the calls taken, "float64, nearly sorted, the last hundredth random", and the local one among the calls left to NumPy, "the last hundredth shuffled".

### Which test, measured

Each figure is the time of one call from Python with hotkernels installed, the minimum of nine rounds, each call on another array of the same kind, with one test switched off in a build made for the measurement (load average 20 to 74):

| Data | Elements | Both tests | No sample | No test after the sort (inexact) | NumPy |
|---|---|---|---|---|---|
| float64, normal | 2,048 | 24.2 µs | 22.9 µs | - | 93.5 µs |
| float64, normal | 1,048,576 | 13.0 ms | 13.0 ms | 9.94 ms | 93.3 ms |
| int64, the whole range | 65,536 | 462 µs | 452 µs | 450 µs | 3.48 ms |
| int64, the whole range | 1,048,576 | 10.1 ms | 10.1 ms | 8.56 ms | 75.3 ms |
| int64, ten values | 65,536 | 1.29 ms | 1.41 ms | | 1.27 ms |
| float64, 1,000 values | 1,048,576 | 63.1 ms | 77.9 ms | | 63.0 ms |
| float64, 1,000 values | 65,536 | 3.65 ms | 4.68 ms | | 3.62 ms |

The sample costs about a microsecond and saves the sort's time on every array of few values; the test after the sort is the price of exactness, and both stay. The first sample, a table that probed for a free slot, cost 5 µs to 7 µs at 2,048 random keys: its probe and the float key's test of the sign were branches the predictor could not learn. Written without branches, and sized to the sample, it costs a microsecond.

## The limit

`ARGSORT_DEFAULT_MIN_N` is 128 on ARM64, as for the stable kinds; on x86-64, where the default kind is never taken, it keeps the 256 it had. It was 256 when this was built; measured again with the code as built, on a pool of 1,024 arrays ([pool-timing-design.md](pool-timing-design.md)), the kernel is 1.16x to 1.17x faster than NumPy at 128 elements and level at 96 (0.96x to 0.98x), so ARM64 takes the default kind from 128, with the stable kinds ([sort-design.md](sort-design.md#the-limit-on-a-pool) has the table). The first measurement, with the limit lowered to 16, each call on another array, with the first, probing sample (load average 44 to 87):

| Data | 64 | 96 | 128 | 192 | 256 | 512 |
|---|---|---|---|---|---|---|
| float64, normal | 0.71x | 0.81x | 1.00x | 1.38x | 1.59x | 2.12x |
| int64, the whole range | 0.65x | 0.81x | 0.99x | 1.31x | 1.59x | 2.18x |
| uint64, the whole range | 0.65x | 0.81x | 0.98x | 1.31x | 1.62x | 2.17x |
| int64, unique ids from 0 | 1.16x | 1.43x | 1.84x | 2.60x | 3.40x | 5.09x |

**Each call on another array.** Timed on one array sorted over and over, as `delivery time` timed every statement when this was built, NumPy's quicksort looks three to four times faster below a few thousand elements than it is on fresh data: 2.6 µs against 9.1 µs at 256 float64, 9.7 µs against 44 µs at 1,024. The branch predictor learns that one array's partitioning. Timed that way the kernel was slower than NumPy up to 1,280 elements, and the limit would have been set at 2,048 for an advantage that real data, a different array each call, does not give. The figures here and in [Measured](#measured) use a pool of different arrays, as many as fit in 64 MB up to 256 of them, one per call; `delivery time`'s own figures at 4,096 elements are in [Measured](#measured) too, from before it timed sorts on a pool. [Issue 464](https://github.com/sofeikov/hotkernels/issues/464) asked whether the other limits of sorts and searches were set the same way; they were, and `delivery time` now times every sort, search and selection on a pool ([pool-timing-design.md](pool-timing-design.md)).

## Other platforms

On x86-64 NumPy 2 hands 64-bit argsorts of the default kind to x86-simd-sort, with AVX-512 or AVX2, whose sorting networks order equal keys in their own way, unlike ARM64's introsort. The answer would be exact there too: a call with a tie is NumPy's, and without one every correct sort agrees. But the speed is not there, and **on x86-64 the binding leaves every argsort of the default kind to NumPy**, once it has read the arguments and before it reads the array (`argsort_default_taken` in `hook_method.c`; `hotkernels.profile()` reports the decline). `report()` shows the three rows as ARM64 only.

Measured after the building, from Python on an Intel Core i5-14600KF with NumPy's AVX2 sort, each call on another array as in [Measured](#measured), the minimum of nine rounds, on a quiet machine (load average under 1), NumPy's time divided by the binding's:

| Data | 256 | 1,024 | 4,096 | 65,536 | 1,048,576 |
|---|---|---|---|---|---|
| float64, normal | 0.49x | 0.71x | 0.87x | 0.94x | 0.80x (21.1 ms to 26.2 ms) |
| int64, unique ids from 0 | 1.50x | 2.67x | 4.01x | 1.93x | 1.32x |
| int64, the whole range | 0.63x | 1.22x | 1.57x | 1.54x | 1.10x |
| uint64, the whole range | 0.67x | 1.38x | 1.74x | 1.72x | 1.18x |
| float64, already sorted | 0.88x | 0.62x | 0.85x | 1.08x | 1.08x |
| int64, ten values: NumPy's, found by the sample | 0.90x | 0.91x | 0.91x | 0.96x | 0.98x |
| int64, each value twice: NumPy's | 0.90x | 0.92x | 0.98x | 1.00x | 0.61x (25.2 ms to 41.3 ms) |
| uint64, each value twice: NumPy's | 0.91x | 0.92x | 0.98x | 1.00x | 0.63x |
| int64, one late tie: NumPy's, found after the sort | 0.90x | 0.90x | 0.81x | 0.67x | 0.58x |
| float64, one late tie: NumPy's, found after the sort | 0.64x | 0.74x | 0.47x | 0.49x | 0.45x (21.4 ms to 47.4 ms) |

- **float64 is slower than NumPy at every size.** x86-simd-sort sorts a million float64 in 21 ms, where ARM64's introsort takes 92 ms; the radix sort and its tests take 26 ms.
- **int64 and uint64 gain from 1,024 elements, but no size range is safe.** A tie is only known after the sort, so the array that holds one pays the kernel's sort on top of NumPy's: 0.58x to 0.67x at a million elements, 0.81x at 4,096. Even the sample's microsecond costs a tenth at 256 elements. The rule for the hook is that no call is slower than NumPy, and nothing about the array before the sort tells the gaining calls from the losing ones.
- **What would change it.** A faster radix sort on x86-64 would not remove the cost of a tie found late. An exact stable sort faster than x86-simd-sort's argsort, or a test for ties cheaper than the sort, would. Until then the stable kinds, which NumPy sorts by timsort on x86-64 too, are where the kernels gain there.

With the call left to NumPy, `uv run delivery time --only argsort` on the same machine has every statement of the default kind within 2% of NumPy: +0.1% for float64 at 4,096 and 1,048,576 elements (39.2 µs, 20.8 ms), where the kernel had been 0.80x at a million, and +1.2% to +1.9% at 16, the hook's reading of the arguments.

## Measured

From Python, each call on another array of the same kind, the minimum of nine rounds alternating between NumPy and hotkernels (load average 7 at the start, 31 at the end):

| Data | 256 | 1,024 | 4,096 | 65,536 | 1,048,576 |
|---|---|---|---|---|---|
| float64, normal | 1.73x | 2.92x | 4.83x | 6.51x | 7.31x (92.2 ms to 12.6 ms) |
| int64, unique ids from 0 | 4.09x | 7.10x | 11.9x | 13.2x | 7.68x (73.7 ms to 9.61 ms) |
| int64, the whole range | 1.80x | 3.31x | 5.34x | 7.25x | 7.18x |
| uint64, the whole range | 1.82x | 3.23x | 5.46x | 7.22x | 7.53x |
| float64, already sorted | 1.19x | 1.50x | 3.43x | 5.30x | 8.00x (8.10 ms to 1.01 ms) |
| int64, ten values: NumPy's, found by the sample | 0.93x | 0.93x | 0.98x | 0.98x | 1.00x |
| float64, 1,000 values: NumPy's, found by the sample | 0.95x | 0.95x | 1.00x | 1.00x | 1.00x |
| int64, each value twice: NumPy's | 0.97x | 0.96x | 0.99x | 1.00x | 0.91x |
| float64, one late tie: NumPy's, found after the sort | 0.86x | 0.91x | 0.83x | 0.87x | 0.89x |

An array of up to 1,024 elements is sampled whole, so a tie there is usually found before the sort; one the table's lossy slots hide is found after it. Each value held twice is found by the sample at small sizes and after the sort at a million.

`uv run delivery time --only argsort`, which times every statement on one array (load average 31 to 63):

| Statement | Data | 4,096 elements | 1,048,576 |
|---|---|---|---|
| `np.argsort(x)` | float64 | 3.83x | 7.61x (92.7 ms to 12.2 ms) |
| `np.argsort(x)` | int64, unique ids | 8.50x | 8.08x |
| `x.argsort(kind='quicksort')` | int64, the whole range | 3.91x | 7.74x |
| `np.argsort(x)` | uint64, the whole range | 4.67x | 7.64x |
| `np.argsort(x)` | float64, already sorted | 3.39x | 8.08x |
| `np.argsort(x)` | int64, ten values: NumPy's | 7.0% slower | 0.7% slower |
| `np.argsort(x)` | int64, each value twice: NumPy's | 3.8% slower | 13.0% slower |
| `np.argsort(x)` | float64, one late tie: NumPy's | 25.7% slower | 12.1% slower |
| `np.argsort(x)` | float64, nearly sorted: NumPy's | 6.3% slower | 0.2% slower |

At 16 elements every statement is NumPy's and within 2% of it. The 7% on ten values at 4,096 elements is the timing on one array: on fresh arrays the same call is within 2% (above).

`uv run delivery check` passes, 704,955 cases, with 30,515 for `argsort`: the default kind's spellings, every value class at every size with the rule that no array with a tie is taken, and cases that put one tie where each test must find it: the two smallest or two largest elements equal, the first or last element equal to one in the middle, all elements equal, a sorted array with one tie, -0.0 with 0.0, two NaNs of the same or other bits, a NaN beside a tie of the largest numbers, infinities, and the integers whose bits are all ones once and twice, at 255, 256, 1,024, 1,025 and 100,003 elements.

## What changed in the building

| Planned | Built | Why |
|---|---|---|
| A sample whose table probes for a free slot, and which proves an array of up to 1,024 elements free of ties so that the test after the sort can be skipped | A table without branches that keeps the last key per slot, and the test after the sort on every sorted call | The probing table cost 5 µs to 7 µs at 2,048 random keys, its branches mispredicted; the branch-free one costs a microsecond but can miss a tie, so it can no longer prove there is none |
| The look at order, then the sample | The sample, then the look | On data of few values the look costs more than the sample; the sample first made tied arrays of 256 elements 6% slower than NumPy instead of 12%. Already sorted arrays pay the sample first, about a microsecond |
| The limit measured on one array, as `delivery time` measures | Measured on a pool of arrays | See [The limit](#the-limit) |
| The same calls taken on x86-64, the limit perhaps higher | None taken on x86-64 | Measured after the building: NumPy's vector sort is faster on float64 at every size, and ties cost up to 0.45x. See [Other platforms](#other-platforms) |
| Every array nearly in order left to NumPy | On ARM64, from 4,096 elements, one whose stray elements belong past the middle of its long run goes to the kernel ([issue 466](https://github.com/sofeikov/hotkernels/issues/466)) | NumPy's quicksort is slow on those, 1.4x to 2.6x slower than the kernel; see [Input nearly in order](#input-nearly-in-order) |

## Not done

- **Nearly sorted int64 whose stray elements belong near where they are,** where the kernel is 1.10x to 1.34x faster from 65,536 elements: see [Input nearly in order](#input-nearly-in-order).

## Documents that change

`docs/delivery-design.md` (the hook table), `docs/sort-design.md` ([The default kind](sort-design.md#the-default-kind)), `docsite/pages/start.md`, `docsite/pages/report/delivery.md` (the table of calls and the total of `delivery check`), `docsite/static/widgets/router.js`, `hotkernels/README.md`, `README.md` and `docsite/pages/report/index.md` (the total of `delivery check`).
