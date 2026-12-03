# nanmean_rows_f64 attempts (x86-64)

Attempt 1 is the naive C. The attempts after it are assembly, on the Intel Core i5-14600KF (Linux), native, with other judges running on the machine: the load average is given with each figure.

## 1. The naive C: eight rows at a time, a column at a time

- **Idea:** as on ARM64: bottleneck sums one row at a time, each addition waiting for the one before. Carry eight rows together, one accumulator each, and walk the columns in order: each row keeps bottleneck's order, so the result is the same bits, and the eight additions of a column are independent, so they overlap.
- **check:** not run on x86-64 here; `delivery check` in the Linux CI job covers the hook
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** no figure.

## 2. Assembly: eight rows' chains in two vectors, columns made by 16-byte loads and unpacks, the NaN test on every column

- **Idea:** one row to a lane, eight rows at a time in two vectors of four rows, so that eight chains of additions in bottleneck's order run side by side. A vector of one column of four rows comes from 16-byte loads: two columns of rows 0 and 2 in one vector (`vmovupd` and `vinsertf128` from memory), of rows 1 and 3 in another, then `vunpcklpd` and `vunpckhpd`; four columns at a time, then two, then one (`vmovsd`, `vmovhpd`). Per column vector `vcmpordpd`, `vandpd` (a NaN adds +0.0), `vaddpd`, and the mask subtracted from the counts. The last rows end with the last eight rows again; 4 to 7 rows four at a time; fewer a row at a time. The means divide by the count made at least 1, and a count of 0 gives NaN, so no division is by zero.
- **check:** pass
- **compare:** n/a (first assembly). `run` at a load average of 6.1: 2.66x [2.65 – 2.66] over the naive C across the six timed tables. Random values: default (37 columns) 2.51x (2.87x at 4,096, 1.27x at 16,777,216), rows of 4 3.10x (3.7x up to 65,536), rows of 252 2.32x (11.7x at 256, one row, 2.6x at 4,096). With a NaN in one element of 1,000 about the same: 2.70x, 3.04x, 2.36x.
- **Kept:** yes
- **Notes:** about 0.11 ns per element in the first-level cache at 37 and 252 columns, 0.6 cycles: per vector of four elements half a `vinsertf128` and an unpack to make it and four instructions to take it, on the three vector ports. Rows of 4 wait on `vdivpd`, two per eight rows. With the output 16 bytes behind the input the speed is the same (1.03x overall in `run`'s second table).
