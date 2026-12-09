# nanmin_rows_f64 attempts (x86-64)

Siblings (see [Families](../../README.md#families)): `nanmax_rows_f64` (the other direction). After a kept change, check whether it carries to each.

Attempt 1 is the naive C. The attempts after it are assembly, on the Intel Core i5-14600KF (Linux), native, with other judges running on the machine: the load average is given with each figure.

## 1. The naive C: eight lanes per row, then the sign of a zero

- **Idea:** as on ARM64: every result but a zero has one bit pattern among the elements equal to it, so a row can be taken eight elements at a time, each lane keeping bottleneck's test, and the lanes combined by value; a zero result then takes the sign of the row's last zero, and a result of the starting infinity is kept only if the row holds a number.
- **check:** not run on x86-64 here; `delivery check` in the Linux CI job covers the hook
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** no figure.

## 2. Assembly: nanmax_rows_f64's kernel with `vminpd`, four rows at a time for 4 to 63 columns

- **Idea:** the x86-64 kernel of `nanmax_rows_f64` as it stands after its attempt 3, mirrored: `vminpd m, v, m` is bottleneck's `v <= extreme` on four elements, m when v is a NaN, and of two equal values the earlier, which differs from bottleneck only for a zero. From 4 to 63 columns with four rows or more, four rows at a time, each row as its first and last 4, 8, 16 or 32 elements into one vector of minima, the four reduced together, stored and tested as one vector; the last rows end with the last four rows again. Other widths a row at a time, eight minima over blocks of 32 from 32 columns. A zero result then takes the sign of the row's last zero, and +inf becomes NaN when the row holds no number.
- **check:** pass
- **compare:** n/a (first assembly). `run` at a load average of 16.9 (the reference loop moved 5.1% during the run): 4.11x [4.09 – 4.12] over the naive C across the three timed sets. Default (37 columns) 2.68x (4.3x at 1,024, 4.1x at 65,536, 1.6x at 16,777,216); rows of 4 9.99x (16x to 17.5x from 256 to 65,536 elements); rows of 252 2.59x (6.0x to 6.4x from 256 to 4,096, 1.35x to 1.5x from 1,048,576, where both wait on memory). Under one row (16 elements at 37 or 252 columns) 0.82x, 1.1 ns against 0.9.
- **Kept:** yes
- **Notes:** with the output 16 bytes behind the input the speed is the same (1.02x overall in `run`'s second table).
