# unique_counts_i64 attempts (arm64)

All runs on an Apple M1 Pro (macOS, native), with `--unlocked`: the spec and naive C are new on this branch and not yet on `main`. Other agents were building and timing on the same machine throughout, at load averages of 9 to 18, so every figure is rough and the ratios are what to read.

What the naive C costs here (Apple clang, `-O3`): one load, test, increment and store of an int64 counter per element, unrolled. On binary labels about 1.9 ns per element from 4,096 elements up: neighbouring elements share a counter half the time and each waits for the other's store. On ten classes about 0.48 ns.

## 1. bincount_i64's kernel, with lo subtracted from each element as it is loaded

- **Idea:** the counts are `bincount_i64` of `x - lo`, so take that kernel whole (its pair table for at most 64 values from 8,192 elements, its four and eight tables of 32-bit counters on the stack, its sample of the data) and subtract `lo` straight after each load. `span` takes `x3`, the register of its `bins`; `lo` waits in `d31` and each path keeps it in an integer register it does not use (`x10`, `x17` in the pair path, `x1` in the eight-table path with the counts pointer in `d29`). One `sub` per element more.
- **check:** pass
- **compare:** n/a (first version). `run`: 2.05x [2.04 – 2.05] over the naive C overall, 14.5x over NumPy. Load average 13 to 18.
- **Kept:** yes
- **Notes:** binary labels 3.54x over the naive C overall (420 µs against 1.97 ms at a million, 0.40 ns per element), 2.8x over NumPy there, whose sort of two values is fast. Ten classes 1.43x (312 µs at a million, 0.30 ns per element), 13.6x over NumPy. With the range of 256 the same within a few percent. At 16 elements 1.04x to 1.18x. No stall with the output just behind the input.

## 2. Two values or fewer in NEON, with no table

- **Idea:** binary labels reach the kernel with `span = 2`, and every path of attempt 1 then waits on the store of a counter that the element before touched half the time. With at most two values each element can be compared with both instead: eight elements per step as four vectors, `cmeq` against `lo` and `lo + 1`, the -1 of a match subtracted from one of eight vector accumulators (one per value and vector, so none waits for another within a step), from 16 elements. The spec now times the range of two values (`binary`), the one the binding passes for labels 0 and 1, which attempt 1's figures did not include.
- **check:** pass
- **compare:** significantly faster, 1.425x [1.420 – 1.430], all of it on the new timed range; the others unchanged
- **Kept:** yes
- **Notes:** binary labels with `span = 2`: 184 µs at a million (0.18 ns per element) against 326 µs for attempt 1, 10.8x over the naive C and 6.6x over NumPy; 683 ns at 4,096 (11.3x over the naive C); 5 ns at 16. `run`, load average 8 to 9: 2.89x over the naive C overall, 20.3x over NumPy. Not tried for three or four values: twice the comparisons, which by a count of instructions would come to about the tables' 0.30 ns per element on ten classes.

## 3. Lower the stack for the tables a page at a time

- **Idea:** the tables of attempt 1 (`bincount_i64`'s) were set up by lowering the stack by more than a page in one step, which the stack rule (docs/stack-probe-design.md) fails. As in `bincount_i64` attempt 9, they now lower it by a `PROBE` macro, one 4 KB page per step with a store into each page.
- **check:** pass, 32,266 cases
- **compare:** no significant difference, 1.000x [0.999 – 1.000]
- **Kept:** yes: the stack rule requires it, and the exemption for a change a lint rule requires keeps it when `check` passes and `compare` is not significantly slower
- **Notes:** the timed paths run as fast as before, because one store per page costs nothing beside the clearing of the tables. `check` and `compare` ran with `--unlocked`, because this change also adds the rule to the judge and the judge then differs from `main`. The version at `HEAD` fails the new rule and was timed all the same. The 1-minute load average was 49 at the start and 40 at the end during `compare`, after a 20-minute wait for it to fall below 8, so the interval is wider than on a quiet machine.
