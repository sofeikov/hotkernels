# nanmean_rows_f64 attempts (arm64)

Attempt 1 is the naive C. The attempts after it are assembly, on the Apple M1 Pro (macOS), native, with other jobs on the machine (other agents, CI runners): the load average is given with each figure. `judge check` runs with `--unlocked` throughout, because the spec and the naive C are new and not yet on `main`.

## 1. The naive C: eight rows at a time, a column at a time

- **Idea:** bottleneck sums one row at a time, each addition waiting for the one before. Carry eight rows together, one accumulator each, and walk the columns in order: each row keeps bottleneck's order, so the result is the same bits, and the eight additions of a column are independent, so they overlap.
- **check:** pass (`--unlocked`: the spec is not on `main`)
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** the reference the assembly is judged against.

## 2. Assembly: eight rows' chains in four vectors, a fast pass without the NaN test

- **Idea:** eight rows side by side, a column at a time, as the naive C does, but in four vectors of two rows (the second row of each pair loaded into the high lane with `ld1`), so a column is eight loads and four `fadd`. A first pass adds without any NaN test: a NaN anywhere makes the row's sum NaN, so every 64 columns the sums are tested with `fmax`, and a NaN sends the block to an exact pass from its first column (`fcmeq`, `and`, `fadd`, and the mask subtracted from a count). A block that needed the exact pass starts the next one in it, until a block finds no NaN, so data where every row holds a NaN (a frame of returns after `pct_change()`) pays for one wasted pass, not one per block. A block past the last row repeats the last row in its spare lanes. A row with no number gets NaN without a division by zero.
- **check:** pass
- **compare:** n/a (first assembly). `run` at a load average of 47 to 129: 1.67x [1.67 – 1.68] over the naive C across the six timed tables. Random values: default (37 columns) 1.88x, rows of 4 2.34x, rows of 252 1.57x. With a NaN in one element of 1,000: 1.32x, 2.06x and 1.17x; rows of 252 at 1,024 elements (four rows, nearly all with a NaN) are 0.89x, the fast pass wasted before the exact one.
- **Kept:** yes
- **Notes:** without NaN about 0.12 ns per element in the first-level cache, three cycles per column of eight rows: the latency of one `fadd`, which each row's chain waits on. Sixteen rows at once would halve that, at twice the registers. With the output 16 bytes behind the input the speed is the same.
