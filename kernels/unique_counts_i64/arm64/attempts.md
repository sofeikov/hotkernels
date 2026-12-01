# unique_counts_i64 attempts (arm64)

All runs on an Apple M1 Pro (macOS, native), with `--unlocked`: the spec and naive C are new on this branch and not yet on `main`. Other agents were building and timing on the same machine throughout, at load averages of 9 to 18, so every figure is rough and the ratios are what to read.

What the naive C costs here (Apple clang, `-O3`): one load, test, increment and store of an int64 counter per element, unrolled. On binary labels about 1.9 ns per element from 4,096 elements up: neighbouring elements share a counter half the time and each waits for the other's store. On ten classes about 0.48 ns.

## 1. bincount_i64's kernel, with lo subtracted from each element as it is loaded

- **Idea:** the counts are `bincount_i64` of `x - lo`, so take that kernel whole (its pair table for at most 64 values from 8,192 elements, its four and eight tables of 32-bit counters on the stack, its sample of the data) and subtract `lo` straight after each load. `span` takes `x3`, the register of its `bins`; `lo` waits in `d31` and each path keeps it in an integer register it does not use (`x10`, `x17` in the pair path, `x1` in the eight-table path with the counts pointer in `d29`). One `sub` per element more.
- **check:** pass
- **compare:** n/a (first version). `run`: 2.05x [2.04 – 2.05] over the naive C overall, 14.5x over NumPy. Load average 13 to 18.
- **Kept:** yes
- **Notes:** binary labels 3.54x over the naive C overall (420 µs against 1.97 ms at a million, 0.40 ns per element), 2.8x over NumPy there, whose sort of two values is fast. Ten classes 1.43x (312 µs at a million, 0.30 ns per element), 13.6x over NumPy. With the range of 256 the same within a few percent. At 16 elements 1.04x to 1.18x. No stall with the output just behind the input.
