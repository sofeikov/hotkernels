# nanmin_cols_f64 attempts (x86-64)

Siblings (see [Families](../../README.md#families)): `nanmax_cols_f64` (the other direction). After a kept change, check whether it carries to each.

Attempt 1 is the naive C, which shipped on x86-64 until the assembly beside this log ([issue 212](https://github.com/sofeikov/hotkernels/issues/212)). The assembly is [nanmax_cols_f64's](../../nanmax_cols_f64/x86_64/attempts.md) with every comparison reversed: `vminpd` for `vmaxpd`, +inf for -inf, v <= extreme for v >= extreme. The reasoning, the alternatives and their figures are in that log; this one records the reversed kernel's own figures, on the Intel Core i5-14600KF (Linux), native, with other judges running (load average 5 to 11).

## 1. The naive C: 32 columns at a time, a row at a time

- **Idea:** as on ARM64: 32 columns carried together, rows in order, so each column keeps bottleneck's order and the row is vector code.
- **check:** not run on x86-64 here; `judge check --unlocked` runs in the Linux CI job for `nanstd_cols_f64`, and `delivery check` there covers all four
- **compare:** n/a (first version)
- **Kept:** yes, until attempt 2
- **Notes:** no figure of its own; `judge run` of attempt 2 times it.

## 2. First assembly: nanmax_cols_f64's attempt 3 with the comparisons reversed

- **Idea:** a fast pass of one `vminpd acc, v, acc` per vector, which skips a NaN element, quiet or signalling; a vector scan of its results for a zero or +inf, the two results it may get wrong (equal elements keep the first, bottleneck the last; a column of NaN alone stays at +inf); and for any block that holds one, bottleneck's test (`vcmppd` LE_OQ and `vblendvpd`) over all the rows, then NaN for a column left at +inf that holds no number. Blocks of up to 32 columns in registers, rows in tiles of 32 KB.
- **check:** pass. Also a fuzz against the naive C outside the judge, bit for bit, as in nanmax's attempt 3 (200,000 matrices up to 670 elements, 3,000 up to 300,000, with signalling NaNs, both zeros and both infinities): no result differed.
- **compare:** none (first version). `run` at a load average of 5.5: 2.71x [2.71 – 2.71] over the naive C over the three tables, 18.8x over NumPy. Default (37 columns) 2.32x, C-ordered 64 columns 2.42x, rolling windows 3.54x.
- **Kept:** yes

## 3. Return without rows on the fall-through path

- **Idea:** nanmax's attempt 4: return 0 for `n < cols` on the fall-through path.
- **check:** pass
- **compare:** significantly faster, 1.013x [1.008 – 1.018]
- **Kept:** yes
- **Notes:** 16 elements 1.1 ns to 0.9 ns.

## Final result (after attempt 3)

`uv run judge run nanmin_cols_f64 --record` at a load average of 1.3: check PASS (158,874 cases). Overall 2.72x [2.71 – 2.72] over the naive C and 19.4x [19.37 – 19.41] over NumPy's `np.nanmin(view, axis=0)` across the three timed tables. Default (37 columns, C order) 2.36x, C-ordered 64 columns 2.46x, rolling windows of 64 columns 3.45x (4.26x at 1,048,576 elements, 1.96 ms against 8.34 ms; NumPy 19.5 ms). The naive C's time varies from run to run, as nanmax's log notes; the run at a load average of 11 before it gave 2.67x and 18.5x.

Output 16 bytes behind the input (the second table of `run`): level, 1.03x [1.03 – 1.04].

Data whose columns need the exact pass pays for both passes, as for `nanmax_cols_f64`: level with the C from the second-level cache on.
