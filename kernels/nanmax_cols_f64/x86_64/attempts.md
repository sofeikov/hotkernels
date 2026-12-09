# nanmax_cols_f64 attempts (x86-64)

Siblings (see [Families](../../README.md#families)): `nanmin_cols_f64` (the other direction). After a kept change, check whether it carries to each.

Attempt 1 is the naive C, which shipped on x86-64 until the assembly beside this log ([issue 212](https://github.com/sofeikov/hotkernels/issues/212)). Attempts 2 on are assembly, on the Intel Core i5-14600KF (Linux), native, with other judges running on the machine (load average 4 to 11). The idea is the ARM64 kernel's ([arm64/attempts.md](../arm64/attempts.md)): a fast pass of one maximum per vector, and an exact pass for the few results it cannot answer. The instructions are this processor's, and the fast pass has one exception fewer than on ARM64: `vmaxpd` does not quieten a signalling NaN, it returns its second operand.

## 1. The naive C: 32 columns at a time, a row at a time

- **Idea:** as on ARM64: 32 columns carried together, rows in order, so each column keeps bottleneck's order and the row is vector code.
- **check:** not run on x86-64 here; `judge check --unlocked` runs in the Linux CI job for `nanstd_cols_f64`, and `delivery check` there covers all four
- **compare:** n/a (first version)
- **Kept:** yes, until attempt 2
- **Notes:** `judge run` on the i5-14600KF: 37 columns at 16,777,216 elements 13.0 ms, slower than NumPy's `np.nanmax(view, axis=0)` (9.4 ms), because each block of 32 columns reads the whole matrix again; rolling windows of 64 columns 0.13 ns per element at every size.

## 2. First assembly: the exact test, blocks of up to 32 columns in registers, tiles of rows

- **Idea:** bottleneck's test, `vcmppd` (GE_OQ, v >= extreme) and `vblendvpd`, on accumulators of four columns held in ymm0 to ymm7: two instructions per vector where the C has three, since the "found" flag is dropped (a column that ends at -inf is read again at the end, and given NaN if it holds no number). Blocks of 32, 16, 8, 4, 2 or 1 columns, the last one overlapping the one before; rows in tiles of 32 KB so that a matrix wider than one block is read from memory once.
- **check:** pass
- **compare:** none (first version). `run` at a load average of 7: 1.70x [1.69 – 1.71] over the naive C over the three tables, 12.1x over NumPy. Default (37 columns) 1.75x, C-ordered 64 columns 1.80x, rolling windows 1.56x.
- **Kept:** yes
- **Notes:** rolling windows run at 0.073 ns per element, about 1.5 cycles per vector: `vblendvpd` is three micro-operations on this core and the compare a fourth, on three vector ports, so the loop is bound by the ports rather than the loads. 37 columns at 16,777,216 elements 9.25 ms against the C's 19.1 ms. One row of 64 columns (64 elements) 0.87x: the division for the row count and a scalar pass over the results for -inf cost more than the row.

## 3. A fast pass of `vmaxpd`, the exact test only for the columns it cannot answer

- **Idea:** one `vmaxpd acc, v, acc` per vector: acc = v > acc ? v : acc, and acc when either is a NaN, so a NaN element, quiet or signalling, is skipped. Its result is bottleneck's value, so its bits, except for a zero (equal elements keep the first, bottleneck the last, and +0.0 equals -0.0) and -inf (a column of -inf and NaN, or of NaN alone). A vector scan of the results after the fast pass looks for either; if it finds one, the exact pass of attempt 2 runs every block that holds one over all the rows, and the -inf scan follows. Unlike ARM64's `fmaxnm`, `vmaxpd` never turns a signalling NaN into a quiet one, so no status flag needs to be read.
- **check:** pass. Also a fuzz against the naive C outside the judge, bit for bit: 200,000 matrices of 1 to 70 columns, C-ordered, with gaps and as rolling windows, up to 670 elements, drawn from signalling NaNs of both signs, quiet NaNs, both zeros, both infinities, a denormal and small integers, or from random negative numbers with 2% signalling NaNs; and 3,000 of up to 300,000 elements (many tiles). No result differed.
- **compare:** significantly faster, 1.774x [1.762 – 1.786], load average 8. Rolling windows 2.32x (2.5x to 2.6x from 256 elements), default and C-ordered 64 columns about 1.5x.
- **Kept:** yes
- **Notes:** rolling windows now 0.030 ns per element, about 1.6 vectors a cycle against two loads a cycle. Data that needs the exact pass pays for both passes: timed outside the judge (best of 15, 64 columns C-ordered, every column's maximum a zero somewhere among negative numbers), 4,096 rows take 44 µs against 20 µs for random data, level with the C (1.07x); 64 rows 0.5 µs, 1.2x.

## 4. Return without rows on the fall-through path

- **Idea:** `n < cols` (no row) returned through a taken branch to the end of the function; return on the fall-through instead, with the result zeroed before the compare.
- **check:** pass
- **compare:** significantly faster, 1.011x [1.009 – 1.013]
- **Kept:** yes
- **Notes:** 16 elements (no row at 37 or 64 columns) 1.1 ns to 0.9 ns, level with the C; every other size unchanged.

## 5. The exact pass as two `vmaxpd` per vector

- **Idea:** bottleneck's test without a blend: v' = `vmaxpd(v, -inf)` is v, or -inf for a NaN; then extreme = `vmaxpd(extreme, v')` returns v' when the two are equal, so the last of equal elements wins. Two instructions on the two ports for maxima, where `vcmppd` and `vblendvpd` are four micro-operations. Aimed at data that needs the exact pass.
- **check:** pass, and the fuzz of attempt 3: no result differed.
- **compare:** no significant difference, 1.000x [0.997 – 1.002]
- **Kept:** no
- **Notes:** the judge's timed data never reaches the exact pass. Outside the judge, on the data of attempt 3's note: 64 rows 0.5 µs to 0.3 µs, 4,096 rows unchanged (44 µs to 43 µs), where the exact pass reads the matrix from the second-level cache and the loads, not the ports, set its pace.

## Final result (after attempt 4)

`uv run judge run nanmax_cols_f64 --record` at a load average of 1.3: check PASS (158,874 cases). Overall 3.11x [3.11 – 3.11] over the naive C and 19.3x [19.25 – 19.30] over NumPy's `np.nanmax(view, axis=0)` across the three timed tables. Default (37 columns, C order) 2.56x, C-ordered 64 columns 2.89x, rolling windows of 64 columns 4.07x (5.01x at 1,048,576 elements, 1.96 ms against 9.81 ms; NumPy 19.5 ms). At 1,048,576 elements C-ordered the kernel is 3.4x to 4.3x faster than NumPy, and at 16,777,216 1.77x to 1.92x, where memory sets the pace.

The naive C's time varies from run to run where the kernel's does not: on the rolling windows at 1,048,576 elements it took 8.3 ms, 9.8 ms and once 23.4 ms in three runs within ten minutes, the kernel 1.93 to 1.96 ms each time. The run at a load average of 11 just before gave 2.68x over the C and 18.9x over NumPy.

Output 16 bytes behind the input (the second table of `run`): level, 1.03x [1.02 – 1.03] over the sizes from 4,096; the output is written once per tile of rows, so its place does not matter.

Left untried: blocks wider than 32 columns (the fast pass needs a register for each loaded vector, since `vmaxpd` must take the element as its first operand to skip a NaN, so 16 registers hold at most 48 columns), and a tile size tuned per matrix.
