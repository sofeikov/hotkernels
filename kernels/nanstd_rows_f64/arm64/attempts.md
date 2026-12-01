# nanstd_rows_f64 attempts (arm64)

Attempt 1 is the naive C. The attempts after it are assembly, on the Apple M1 Pro (macOS), native, with other jobs on the machine (other agents, CI runners): the load average is given with each figure. `judge check` runs with `--unlocked` throughout, because the spec and the naive C are new and not yet on `main`.

## 1. The naive C: eight rows at a time, a column at a time

- **Idea:** bottleneck sums one row at a time, each addition waiting for the one before. Carry eight rows together, one accumulator each, and walk the columns in order: each row keeps bottleneck's order, so the result is the same bits, and the eight additions of a column are independent, so they overlap.
- **check:** pass (`--unlocked`: the spec is not on `main`)
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** the reference the assembly is judged against.

## 2. Assembly: nanmean_rows_f64's first pass, a masked second pass with `fmla`

- **Idea:** the first pass is that of `nanmean_rows_f64`: eight rows' chains in four vectors of two rows, plain sums with a test for NaN every 64 columns and an exact pass (masked sums and counts) for a block where one turns up, staying exact until a block finds none. The second pass always masks, `fcmeq`, `fsub` of the mean, `and`, `fmla`: its chain waits four cycles per column on `fmla`, which hides the test. `fmla` rounds the square and the add once, as bottleneck's ARM64 build does. No division by zero: a count of 0 is made 1 for the mean, and a count that does not exceed ddof makes the divisor 1 and the result NaN.
- **check:** pass
- **compare:** n/a (first assembly). `run` at a load average of 9 to 20: 1.58x [1.58 – 1.59] over the naive C across the six timed tables. Random values: default (37 columns) 1.68x, rows of 4 1.97x, rows of 252 1.44x (2.1x at 4,096 elements, 1.09x at 1,024, four rows). With a NaN in one element of 1,000: 1.42x, 1.87x and 1.25x; rows of 252 at 1,024 elements are 0.91x.
- **Kept:** yes
- **Notes:** without NaN about 0.34 ns per element in the first-level cache: three cycles per column for the first pass, four for the second, the latencies of `fadd` and `fmla`. With the output 16 bytes behind the input the speed is the same.
