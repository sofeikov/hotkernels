# Elementwise loops on ARM64

[Issue 239](https://github.com/sofeikov/hotkernels/issues/239) found that NumPy's plain elementwise loops make up about a tenth of a tabular workload, and that on x86-64 every one of them is an AVX2 loop running at the speed of memory, so a kernel has nothing to find there. It asked whether the same holds on ARM64. This document is the answer for the Apple M1 Pro.

Every figure here is ARM64's: Apple M1 Pro, macOS, NumPy 2.5.5, CPython 3.13, Apple clang 21. The survey ran while other work ran on the machine (load average 20 to 32), so single figures are rough. The ratios are steadier, since NumPy and the C are timed in turn. The issue's own figures are x86-64's.

## Summary

- **The float64 comparisons are not at the speed of memory.** `x < y`, `x <= y`, `x == y` and `x != y` on float64 take about 0.34 ns per element at every size, in the caches and beyond them alike, so NumPy's loop, not memory, is the limit. Naive C is 1.3x to 1.8x faster against an array and 2.3x to 3.6x faster against a scalar (`x < 0.5`). Against a scalar NumPy is 3.3x to 4.8x the floor of the bytes it moves. This is the one place in the issue's list with room for a kernel on ARM64, and it is now served: a loop of the binding's for all six comparisons makes `x < 0.5` about 3.3x faster than NumPy at a million elements and 2.2x at 16 million, and `x < y` 1.3x ([below](#what-was-built-the-comparison-loops)).
- **Everything else is at the compiler's speed.** int64 add, subtract, maximum and minimum, float32 and float64 add, multiply and divide, the int64 comparisons, `np.isnan`, and `&`, `|` and `~` on bool are within about 1.1x of naive C from a million elements up. Their distance from the copy floor (1.1x to 1.8x) is the C's as well, so a kernel would have to beat the compiler's loop, not NumPy's.
- **Two smaller gaps, in the caches only.** int64 multiply is 1.32x the C at 65,536 elements (ARM64 has no single vector instruction for it) and 1.06x at a million. Boolean `&` and `|` are 2.1x the C at 65,536 elements and 1.1x at a million. Both are inside the second-level cache, where a call on 65,536 elements takes 3 to 30 µs, and both fade once memory is the limit.

## How it was measured

`uv run survey run --only "ew "`, recorded in [survey/results/apple-m1-pro-elementwise.md](../survey/results/apple-m1-pro-elementwise.md). Each NumPy statement is timed against the naive C loop a compiler is given (`ew_*` in `survey/naive.c`). The C allocates its output on every call, as NumPy does.

The floor is measured on the same run, as `x.copy()` of float64, float32 and bool, scaled by the bytes each operation moves:
- a binary operation on float64 moves three arrays of 8 bytes, 1.5 copies;
- a comparison of two float64 arrays moves 8 + 8 + 1 bytes;
- a comparison with a scalar moves 8 + 1 bytes.

## The float64 comparisons

Nanoseconds per element, NumPy's best time:

| Statement | 65,536 | 1,048,576 | 16,777,216 | NumPy / C at 16,777,216 |
|---|---|---|---|---|
| `x < y`, float64 | 0.346 | 0.350 | 0.348 | 1.26x |
| `x < 0.5`, float64 | 0.346 | 0.341 | 0.339 | 2.31x |
| `x < y`, int64, for comparison | 0.201 | 0.257 | 0.291 | 0.99x |
| `x < 0`, int64, for comparison | 0.111 | 0.106 | 0.152 | 1.01x |
| copy of float64, for scale | 0.127 | 0.147 | 0.183 | |

The same holds for `<=`, `==` and `!=`, to within 1%. The int64 comparisons write the same bool array and follow the size of the data. The float64 ones stay at one time per element whatever the size, which is what a loop limited by its own instructions looks like. The naive C is a plain loop that clang vectorises against a scalar; against an array the C is close to the int64 figures.

The result is a bool array of NumPy's, bit for bit, so a kernel needs no tolerance. NaN compares unequal and unordered, as `fcmeq`, `fcmgt` and `fcmge` already do.

## What it would be worth

Per call, up to the factors above: about 2.3x for a comparison with a scalar on 16 million elements and 3.4x on a million, which is how filters are usually written (`x[x > t]`, `np.where(x < 0.5, ...)`). Across the issue's workload, comparisons were 2.1% of the time on x86-64, and the issue gives no ARM64 profile of it.

The follow-up was [issue 360](https://github.com/sofeikov/hotkernels/issues/360): a kernel for the float64 comparisons on ARM64. It is built; see the next section.

## What was built: the comparison loops

On ARM64 the binding replaces the `dd->?` inner loop of each of the six comparison ufuncs, `less`, `less_equal`, `greater`, `greater_equal`, `equal` and `not_equal`, with a loop of its own in `hook_loop.c`, as it replaces the in-place arithmetic loops ([gradient-step-findings.md](gradient-step-findings.md)). It takes the call when both inputs are float64, the output is bool and steps by one byte, each input steps by one element or by zero (a number, or an operand broadcast along the loop), and the output shares no byte with an input; anything else goes to NumPy's loop. Every spelling reaches it: `x < y`, `x < 0.5`, `0.5 < x` (which Python turns into `x > 0.5`), `np.float64(0.5) < x` and `np.less(0.5, x)` (the number first), `out=`, `where=`, subclasses, and the comparisons NumPy's own Python code makes. On arrays of up to 16,384 elements the ufunc lane calls it, as the loop NumPy would run.

**A loop of the binding's, not a kernel of the judge's.** Six comparisons, each against an array, a number second or a number first, are eighteen loops; under the judge's rule of one exported symbol per kernel that is eighteen kernels, specs and naive references for a loop body of a dozen instructions. The arithmetic loops in place set the precedent: a loop that is NumPy's own operation done faster lives in the binding, as C with NEON intrinsics, and `delivery check` compares it with NumPy as it does the rest of the binding. It counts in `report()` as six rows marked C, one per comparison, which the count of kernels leaves out.

**The loop.** 16 elements per step: eight registers of two float64 compared against eight (or against one register holding the number twice) by `fcmgt`, `fcmge` or `fcmeq`, which set each 64-bit lane to all ones or all zeros; three rounds of `uzp1` keep the low byte of every lane and pack the 16 answers into one register; an `and` with 1 turns them into bools, and for `not_equal` a `bic` turns `equal`'s answers around. An array of 16 elements or more ends with one step over its last 16, which overlaps the step before and writes the same answers again; that is why the output must share no byte with an input. Under 16 elements each comparison is one C comparison. The answers are NumPy's by construction: the instructions find a NaN unordered and unequal, of any sign, payload or quietness, and +0.0 equal to -0.0.

**Floating-point flags.** `fcmgt` and `fcmge` raise the invalid-operation flag on any NaN, quiet or signalling, and `fcmeq` on a signalling one; they are the instructions NumPy's own loops use, so they are not quiet. What NumPy's loops do is clear the flags when they end. Measured on NumPy 2.5.5 by calling each `dd->?` loop directly with every flag of FPSR set beforehand: the loops left inexact and input-denormal set and cleared invalid, divide-by-zero, overflow and underflow, whatever the data (`npy_clear_floatstatus_barrier` in NumPy's source). With the flags clear beforehand and quiet or signalling NaNs in the data, they left none. NumPy's `ufunc._get_strided_loop` reports the comparison loops as able to raise floating-point errors, so NumPy reads the flags after each call; finding them clear, it never warns, and `np.errstate(invalid="raise")` with `np.array([np.nan]) < 1.0` returns `[False]`, as do signalling NaNs. The binding's loops end the same way, `feclearexcept` of those four flags, and the same measurement gives the same flags with hotkernels installed. `delivery check` compares the flags left after each form of comparison, and the results and warnings under `np.errstate(all=...)` set to raise, warn and ignore; and `install()`'s probe of each loop compares under `np.errstate(all="raise")`, so a loop that left the flag set would not be installed.

**What it gives.** Measured from Python with `uv run delivery time --only compare` on the Apple M1 Pro, NumPy 2.5.5, with the machine in use (load average 5.4 to 8, ten cores), so the figures are rough:

| Statement | 65,536 | 1,048,576 | 16,777,216 |
|---|---|---|---|
| `x < 0.0`, float64 | 23.2 µs to 6.96 µs, 3.34x | 367 µs to 112 µs, 3.27x | 5.77 ms to 2.59 ms, 2.23x |
| `x < y`, float64 | 23.1 µs to 13.3 µs, 1.73x | 370 µs to 285 µs, 1.30x | 5.92 ms to 4.56 ms, 1.30x |
| `x == y`, float64 | 22.7 µs to 13.1 µs, 1.73x | 369 µs to 276 µs, 1.33x | 5.95 ms to 4.61 ms, 1.29x |

That is 0.10 to 0.15 ns per element against a number and 0.20 to 0.27 against an array, where NumPy took 0.34 to 0.35 at every size: the int64 comparisons' speed, and the naive C's of the survey. A timing script that alternates plain NumPy and hotkernels, at a load average of 7 to 9, gave the same within a few per cent: `x < 0.5` 3.24x, 3.45x and 2.32x at the three sizes, `x < y` 1.74x, 1.32x and 1.29x, and `x != 0.5` as `x < 0.5`. Below 65,536 elements the lane's own saving comes first: `x < 0.5` on 1,000 elements took 272 ns against NumPy's 784, and `x[::2] < 0.0`, which goes to NumPy's loop, takes the same time with hotkernels as without (within 0.4%).

NumPy may hand the loop one call in pieces: a call that NumPy buffers, such as float32 against float64 or every second column of a matrix, comes in runs of up to 8,192 elements, and a non-contiguous matrix row by row. Each piece is counted in `report()`, as for the in-place loops.

## The other loops

The rest of the survey's table, at 1,048,576 elements (NumPy against naive C): int64 add 1.02x, subtract 0.96x, multiply 1.06x, maximum 1.05x, minimum 1.00x; float64 add 1.00x, multiply 1.07x, divide 1.10x; float32 add 0.98x, multiply 0.99x, divide 1.01x; int64 comparisons 0.99x to 1.24x; `np.isnan` 1.00x and 1.01x; `&`, `|` and `~` 1.10x to 1.11x. The full table, with every size, is in the result file.
