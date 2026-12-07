# nanstd_rows_f64 attempts (x86-64)

Attempt 1 is the naive C. The attempts after it are assembly, on the Intel Core i5-14600KF (Linux), native, with other judges running on the machine: the load average is given with each figure.

## 1. The naive C: eight rows at a time, a column at a time

- **Idea:** as on ARM64: bottleneck sums one row at a time, each addition waiting for the one before. Carry eight rows together, one accumulator each, and walk the columns in order: each row keeps bottleneck's order, so the result is the same bits, and the eight additions of a column are independent, so they overlap.
- **check:** not run on x86-64 here; `judge check nanstd_rows_f64 --unlocked` runs in the Linux CI job, and `delivery check` in the Linux CI job covers the hook
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** no figure.

## 2. Assembly: nanmean_rows_f64's first pass, a second pass that always tests

- **Idea:** eight rows' chains side by side in two vectors of four rows, the column vectors made from 16-byte loads, `vinsertf128` and unpacks, as in `nanmean_rows_f64`'s x86-64 kernel after its attempt 3: the first pass in blocks of 64 columns without the NaN test, the sums tested after each block and the block taken again exactly when one is NaN. The second pass always tests: `vcmpunordpd`, `vsubpd` of the mean, `vandnpd`, `vmulpd`, `vaddpd`, the square rounded and then the sum, as bottleneck's x86-64 build computes it. count - ddof is any int64, and becomes a double exactly as a conversion rounds it: its high and low 32 bits made exact doubles with constants, and added once. No division by zero: the mean divides by a count made at least 1, the variance by count - ddof made at least 1, and a row whose count does not exceed ddof is NaN. 4 to 7 rows four at a time; fewer a row at a time, by scalar code.
- **check:** pass
- **compare:** n/a (first assembly). `run` at a load average of 5.6: 2.79x [2.78 – 2.79] over the naive C across the six timed tables. Random values: default (37 columns) 2.85x (3.2x at 4,096, 1.65x at 16,777,216), rows of 4 3.30x, rows of 252 2.55x (10.7x at 256, one row; 3.3x at 4,096). With a NaN in one element of 1,000: 2.60x, 3.24x and 2.31x.
- **Kept:** yes
- **Notes:** rows of 4 wait on the divider: two `vdivpd` and a `vsqrtpd` for every four rows. With the output 16 bytes behind the input the speed is the same at every size but 1,048,576, where it was 1.37x faster than with the output clear (1.08x overall in `run`'s second table), which is the noise of the memory-bound sizes.

## 3. The second pass without the test for rows that hold no NaN

- **Idea:** the first pass's counts say whether any of a group's rows holds a NaN: each is still cols if not. Then the second pass needs no test and no mask, `vsubpd`, `vmulpd`, `vaddpd` per column vector, two vector instructions fewer of six on the three vector ports; a group with a NaN takes the tested pass as before.
- **check:** pass
- **compare:** significantly faster, 1.059x [1.057 – 1.060]
- **Kept:** yes
- **Notes:** random values 1.12x to 1.22x at 37 and 252 columns from 256 elements on, 1.04x at 4 columns, which waits on the divider; with a NaN in one element of 1,000, where a group of eight rows of 252 nearly always holds one, 1.0x to 1.1x.
