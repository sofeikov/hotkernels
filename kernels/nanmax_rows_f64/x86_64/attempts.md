# nanmax_rows_f64 attempts (x86-64)

Siblings (see [Families](../../README.md#families)): `nanmin_rows_f64` (the other direction). After a kept change, check whether it carries to each.

Attempt 1 is the naive C. The attempts after it are assembly, on the Intel Core i5-14600KF (Linux), native, with other judges running on the machine: the load average is given with each figure.

## 1. The naive C: eight lanes per row, then the sign of a zero

- **Idea:** as on ARM64: every result but a zero has one bit pattern among the elements equal to it, so a row can be taken eight elements at a time, each lane keeping bottleneck's test, and the lanes combined by value; a zero result then takes the sign of the row's last zero, and a result of the starting infinity is kept only if the row holds a number.
- **check:** not run on x86-64 here; `delivery check` in the Linux CI job covers the hook
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** no figure.

## 2. Assembly: four rows at a time for 4 to 31 columns, a row at a time otherwise, `vmaxpd` throughout

- **Idea:** `vmaxpd m, v, m` is bottleneck's test on four elements in one instruction: it gives m when v is a NaN, and of two equal values keeps the earlier, which differs from bottleneck only for a zero. From 4 to 31 columns, with four rows or more, four rows at a time: each row as its first and last 4, 8 or 16 elements, into one vector of maxima (the first vectors against -inf, which takes out a NaN); the four vectors reduced together by two `vperm2f128`, two `vblendpd`, an unpack and three `vmaxpd` into the four rows' results, stored as one vector, and tested as one vector for a zero or -inf. Rows that do not divide by four end with the last four rows again. Other widths a row at a time: eight accumulators over blocks of 32 from 32 columns, the leftover elements one more block ending at the row's end; one element at a time under 4 columns. A zero result then takes the sign of the row's last zero, and -inf becomes NaN when the row holds no number, in one fix-up shared by both ways.
- **check:** pass
- **compare:** n/a (first assembly). `run` at a load average of 5.8: 4.00x [3.98 – 4.03] over the naive C across the three timed sets. Default (37 columns) 2.47x (3.07x at 1,024, 3.79x at 65,536, 1.64x at 16,777,216); rows of 4 10.5x (16x from 256 to 65,536 elements: 0.11 ns per element against 1.7); rows of 252 2.47x (6.1x from 256 to 4,096, 1.4x from 1,048,576, where both wait on memory). Under one row (16 and 64 elements at 252 columns) 0.83x, 1.1 ns against 0.9.
- **Kept:** yes
- **Notes:** with the output 16 bytes behind the input the speed is the same (1.01x overall in `run`'s second table). Rows of 252 run at about 42 cycles per row, near the two `vmaxpd` per cycle the 63 vectors of a row need.

## 3. Four rows at a time up to 63 columns

- **Idea:** take rows of 32 to 63 columns, the default set's 37 among them, four at a time as well: each row as its first 32 and last 32 elements, sixteen vectors into four maxima, then the four rows reduced and tested together as for narrower rows. A row at a time had eight maxima to set up, combine and reduce across lanes, and a scalar test, for 37 elements.
- **check:** pass
- **compare:** significantly faster, 1.016x [1.014 – 1.018], at a load average of 6.4
- **Kept:** yes
- **Notes:** all of it in the default set: 1.24x at 1,024 (77.5 ns to 62.4) and 1.28x at 4,096, nothing from 65,536; 0.86x at 256 (16.8 ns to 19.5), which is six rows, taken as two groups of four overlapping by two. Rows of 4 and 252 unchanged.
