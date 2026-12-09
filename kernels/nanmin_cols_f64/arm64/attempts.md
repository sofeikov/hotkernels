# nanmin_cols_f64 attempts (arm64)

Siblings (see [Families](../../README.md#families)): `nanmax_cols_f64` (the other direction). After a kept change, check whether it carries to each.

Attempt 1 is the naive C, which shipped on ARM64 until the assembly beside this log ([issue 212](https://github.com/sofeikov/hotkernels/issues/212)). It carries 32 columns at once, a row at a time, which keeps bottleneck's order within each column and lets clang make vector code of the row: three operations per vector (compare, select, and an OR for the "found" flag). The target the issue set was NumPy's `np.fmin.reduce` along axis 0, 1.5x faster than the C.

Attempts 2 on are assembly, all on the Apple M1 Pro (macOS), native, with other jobs on the machine (other agents, CI runners): the load average is given with each figure. The kernel is a fast pass of one `fminnm` per vector, and an exact pass (`fcmge` and `bit`, bottleneck's test) for the few results `fminnm` cannot give: see the header of `kernel.s`.

## 1. The naive C: 32 columns at a time, a row at a time

- **Idea:** bottleneck reduces one column at a time, each addition (or comparison) waiting for the one before. Carry 32 columns together, one accumulator each, and walk the rows in order: each column keeps bottleneck's order, so the result is the same bits, and the 32 operations of a row are independent, so clang makes NEON code of them.
- **check:** pass (`--unlocked`: the spec is not on `main`)
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** from Python at 252 × 4,789 against bottleneck's own call, best of 15, Apple M1 Pro at a load average of 14: see [docs/kernel-findings.md](../../../docs/kernel-findings.md#bottlenecks-nan-aware-reductions).

## 2. First assembly: blocks of up to 32 columns in registers, tiles of rows, no "found" flag

- **Idea:** one accumulator of two columns per vector register, `fcmge` (extreme >= v) and `bit` per vector: two operations where the C has three, since the "found" flag is dropped. A column that ends at +inf is read again at the end, only when the largest result is +inf, and given NaN if it holds no number. Blocks of 32, 16, 8, 4 or 2 columns; the columns left after the blocks of 32 are one block of the smallest size that covers them, ending at the last column and overlapping columns already done (a second pass over the same rows gives the same bits). Rows in tiles of 32 KB, each block of a tile starting from `out`, so a matrix of several blocks is read from memory once.
- **check:** pass
- **compare:** none (first version). `run` at a load average of 16 to 22: 2.76x [2.76 – 2.77] over the naive C over all three tables, 12.0x over NumPy. Default (37 columns) 3.25x, C-ordered 64 columns 2.30x, rolling windows of 64 columns 2.83x.
- **Kept:** yes
- **Notes:** rolling windows run at 0.086 ns per element, about 1.8 vectors a cycle: the two operations per vector on four vector pipes. 37 columns at 16,777,216 elements is 5.2x (the C reads the matrix twice); 64 columns C-ordered from 4,194,304 elements is only 1.43x (943 µs, where 37 columns takes 726 µs for the same bytes).

## 3. A fast pass of `fminnm`, an exact pass for the columns it cannot answer

- **Idea:** one `fminnm` per vector of two columns in place of `fcmge` and `bit`. It ignores a quiet NaN and gives bottleneck's value, so its bits, except for a -0.0 result (`fminnm` takes -0.0 as below +0.0 in either order, where bottleneck keeps the last zero; a +0.0 result is right), a +inf result (+inf or no number at all) and a NaN result (a signalling NaN). If the largest result is +inf or NaN, or one is -0.0, the blocks of columns holding such a result are run again exactly (attempt 2's loop over all the rows) and a column still at +inf is read for a number.
- **check:** pass
- **compare:** significantly faster, 1.241x [1.240 – 1.241], load average 26 to 31. Rolling windows 1.38x (1.49x from 256 elements), default 1.21x, C-ordered 64 columns 1.14x; 0.89x to 0.92x at 64 elements (one row).
- **Kept:** no
- **Notes:** wrong for a signalling NaN, which the judge never generates: a fuzz against bottleneck with signalling NaNs among the elements found 2,451 of 20,000 matrices wrong. `fminnm` of a signalling NaN is a quiet NaN, and the next `fminnm` of that quiet NaN with a number is the number, so the column's minimum so far is lost and the result is an ordinary number that no test of the results can catch.

## 4. Attempt 3 with FPSR: a signalling NaN sends the matrix to the exact pass

- **Idea:** `fminnm` raises the invalid-operation flag (FPSR.IOC) for a signalling NaN and for nothing else, so read FPSR after the fast pass and run the exact pass over everything if IOC is set, as `clip_f64` does. A flag the caller left set is cleared before and set again on return (from 4,096 elements; below that the exact pass runs). An unusual FPCR (flush-to-zero, default NaN) takes the exact pass. Under 256 elements of matrix the exact pass runs directly, without reading FPSR.
- **check:** pass. The fuzz of attempt 3 (20,000 matrices of 1 to 79 columns, steps 1, `cols`, `cols + 3` and `2 cols + 1`, zeros of both signs, quiet and signalling NaNs of both signs, infinities): no difference from bottleneck.
- **compare:** significantly faster, 1.213x [1.211 – 1.216], load average 6 to 18. Rolling windows 1.38x, default 1.15x, C-ordered 64 columns 1.13x. Under 256 elements (one or a few rows) the exact pass is 0.76x to 0.94x of attempt 2.
- **Kept:** yes
- **Notes:** the kernel now reads FPSR twice and may write it twice, as `clip_f64` does.

## 5. Tiles of 16 KB

- **Idea:** half the tile of attempt 2, to see which way the tile size goes.
- **check:** pass
- **compare:** significantly faster, 1.020x [1.018 – 1.022], load average 7 to 16. C-ordered 64 columns 1.39x at 4,194,304 elements and 1.59x at 16,777,216 (828 µs to 596 µs, 3.91 ms to 2.47 ms), but 0.92x to 0.93x from 16,384 to 262,144; default 1.07x to 1.08x from 4,194,304; rolling windows unchanged.
- **Kept:** yes
- **Notes:** a matrix larger than the caches is read faster in short tiles, one in the second-level cache in long ones.

## 6. Tiles of 64 KB

- **Idea:** the other direction from attempt 5, against attempt 4's 32 KB (run before attempt 5 was committed).
- **check:** pass
- **compare:** significantly slower, 0.993x [0.990 – 0.996], load average 3 to 15: C-ordered 64 columns 1.04x to 1.05x from 65,536 to 1,048,576 but 0.90x from 4,194,304.
- **Kept:** no

## 7. Tiles of 64 KB for a matrix of up to 16 MB, 16 KB beyond

- **Idea:** attempts 5 and 6 say the second-level cache wants long tiles and memory short ones: choose by the bytes the matrix spans.
- **check:** pass
- **compare:** significantly faster, 1.010x [1.007 – 1.012], load average 3 to 13. C-ordered 64 columns 1.09x to 1.12x from 16,384 to 262,144 elements; the rest unchanged.
- **Kept:** yes

## 8. Rows per tile computed only on the way to the fast pass

- **Idea:** the second `udiv` (rows per tile) and its `mul` and `csel` sat on every call; the exact pass alone, under 256 elements, does not need them.
- **check:** pass
- **compare:** significantly faster, 1.003x [1.002 – 1.004] at a load average of 2.5 to 11, and 1.002x [1.002 – 1.003] repeated at 3.9 to 10: 1.02x to 1.03x at 64 elements (one row), the rest unchanged.
- **Kept:** yes

## 9. The fast pass from 64 elements of matrix

- **Idea:** attempt 4 sends matrices under 256 elements to the exact pass. Is that too many?
- **check:** pass
- **compare:** significantly faster, 1.002x [1.002 – 1.003], load average 4.7 to 9.5: the default at 256 elements (6 rows of 37, 222 elements) 1.30x, but one row of 64 columns 0.91x.
- **Kept:** no: superseded by attempt 10, tried before this was committed.

## 10. The fast pass from 128 elements of matrix

- **Idea:** between attempt 9 and attempt 4: six rows of 37 take the fast pass, one row of 64 the exact one.
- **check:** pass
- **compare:** significantly faster, 1.008x [1.006 – 1.010], load average 10: the default at 256 elements 1.31x, the rest unchanged.
- **Kept:** yes

## 11. One row: copy it, NaN for NaN

- **Idea:** with one row each column's minimum is its element, or NaN for a NaN: a load, an `fcmeq` with itself, a `bif` with NaN and a store per two columns, the last two columns an overlapping vector. No accumulators, no pass over `out` afterwards.
- **check:** pass; the fuzz of attempt 4 with another seed: no difference.
- **compare:** significantly faster, 1.069x [1.067 – 1.071], load average 28 to 39 (another job running): one row 2.61x for 37 columns (15.5 ns to 5.9 ns) and 1.92x for 64; 0.98x to 0.99x at 256 and 1,024 elements in two of the tables.
- **Kept:** yes

## 12. `ldnp` for the blocks of 32 and 16 columns of a matrix larger than the caches

- **Idea:** with `ldnp` in place of `ldp` everywhere (tried first, against attempt 11) the sizes from 4,194,304 elements were 1.04x to 1.07x faster but 262,144 was 0.81x to 0.89x: significantly slower overall, 0.994x [0.990 – 0.997], load average 10 to 28. So only for a matrix of more than 16 MB, the one that already takes short tiles: a copy of the two wide fast blocks with `ldnp`.
- **check:** pass; a check of my own against bottleneck on matrices of 37, 64, 100, 5,000 and 3 columns larger than 16 MB, with NaN, zeros of both signs and a signalling NaN: no difference.
- **compare:** significantly faster, 1.009x [1.006 – 1.012], load average 22 to 25: 1.05x to 1.08x from 4,194,304 elements in the C-ordered tables, the rest unchanged.
- **Kept:** yes

## 13. The fast pass starts from row 0, not from +inf

- **Idea:** load the first row into the accumulators of the first tile and start the loop at row 1: no `dup` and moves, one row less of `fminnm`. A NaN in row 0 acts as +inf would, since `fminnm` of a quiet NaN and a number is the number; a column of nothing but NaN now ends at NaN instead of +inf, and the exact pass redoes it either way. The exact pass still starts from +inf.
- **check:** pass; the fuzz of attempt 4 with another seed: no difference.
- **compare:** significantly faster, 1.004x [1.003 – 1.005], load average 23 to 25: 1.09x and 1.05x at 256 elements (six and four rows), the rest unchanged.
- **Kept:** yes

## 14. Software prefetch eight rows ahead in the fast blocks of 16 and 32 columns

- **Idea:** the second-level-cache sizes run at about 0.1 ns per element against 0.06 in the first-level cache; ask for the row eight rows ahead with `prfm pldl1keep`, one per cache line of the block.
- **check:** pass
- **compare:** significantly slower, 0.857x [0.851 – 0.864], load average 12 to 21: 0.73x to 0.95x everywhere, 0.62x C-ordered beyond the caches. The `prfm` take load slots from a loop that is bound by its loads.
- **Kept:** no

## Final result (after attempt 13)

`uv run judge run nanmin_cols_f64` at a load average of 20.6 falling to 8.1: check PASS (158,874 cases). Overall 3.81x [3.81 – 3.82] over the naive C and 16.1x [16.10 – 16.14] over NumPy's `np.nanmin(view, axis=0)` across the three timed scalar sets.

Default scalar set (37 columns, C-ordered):

| n | kernel | naive C | speedup | NumPy | speedup |
|---|---|---|---|---|---|
| 16 | 1.3 ns | 2.1 ns | 1.59x [1.59 – 1.59] | 218.7 ns | 166x [166 – 166] |
| 64 | 5.9 ns | 39.5 ns | 6.66x [6.63 – 6.69] | 4.2 us | 703x [700 – 704] |
| 256 | 21.4 ns | 128.2 ns | 5.98x [5.92 – 6.03] | 4.2 us | 198x [196 – 199] |
| 1,024 | 74.1 ns | 376.8 ns | 5.08x [5.07 – 5.09] | 4.6 us | 61.7x [61.54 – 61.98] |
| 4,096 | 289.2 ns | 1.4 us | 4.98x [4.94 – 5.02] | 6.0 us | 20.8x [20.62 – 20.93] |
| 16,384 | 1.1 us | 5.4 us | 4.95x [4.94 – 4.97] | 11.5 us | 10.5x [10.46 – 10.51] |
| 65,536 | 7.3 us | 22.4 us | 3.09x [3.08 – 3.10] | 32.4 us | 4.46x [4.45 – 4.47] |
| 262,144 | 29.2 us | 91.4 us | 3.13x [3.11 – 3.16] | 119.3 us | 4.09x [4.07 – 4.12] |
| 1,048,576 | 123.4 us | 389.4 us | 3.15x [3.11 – 3.19] | 476.8 us | 3.86x [3.82 – 3.89] |
| 4,194,304 | 563.6 us | 3.27 ms | 5.81x [5.59 – 5.89] | 1.85 ms | 3.29x [3.24 – 3.34] |
| 16,777,216 | 2.40 ms | 15.57 ms | 6.48x [6.40 – 6.57] | 7.11 ms | 2.96x [2.93 – 3.00] |
| overall | | | 4.29x [4.28 – 4.30] | | 20.1x [20.02 – 20.11] |

64 columns, C-ordered (`c_64`):

| n | kernel | naive C | speedup | NumPy | speedup |
|---|---|---|---|---|---|
| 16 | 1.3 ns | 2.1 ns | 1.59x [1.59 – 1.59] | 217.0 ns | 165x [165 – 165] |
| 64 | 8.9 ns | 44.6 ns | 5.02x [5.01 – 5.02] | 4.2 us | 473x [472 – 474] |
| 256 | 25.9 ns | 90.2 ns | 3.49x [3.47 – 3.50] | 4.2 us | 162x [162 – 163] |
| 1,024 | 70.7 ns | 301.5 ns | 4.27x [4.22 – 4.29] | 4.6 us | 65.3x [64.61 – 65.77] |
| 4,096 | 239.9 ns | 1.1 us | 4.52x [4.52 – 4.53] | 5.6 us | 23.5x [23.44 – 23.52] |
| 16,384 | 967.9 ns | 4.3 us | 4.42x [4.41 – 4.44] | 10.1 us | 10.4x [10.39 – 10.47] |
| 65,536 | 6.6 us | 16.9 us | 2.55x [2.55 – 2.56] | 25.8 us | 3.90x [3.89 – 3.91] |
| 262,144 | 26.5 us | 67.7 us | 2.55x [2.55 – 2.56] | 88.9 us | 3.36x [3.35 – 3.36] |
| 1,048,576 | 109.1 us | 267.5 us | 2.45x [2.44 – 2.47] | 331.8 us | 3.04x [3.03 – 3.07] |
| 4,194,304 | 552.0 us | 1.45 ms | 2.63x [2.61 – 2.66] | 1.31 ms | 2.37x [2.36 – 2.38] |
| 16,777,216 | 2.49 ms | 6.44 ms | 2.59x [2.56 – 2.61] | 5.17 ms | 2.08x [2.05 – 2.10] |
| overall | | | 3.11x [3.10 – 3.11] | | 17.2x [17.20 – 17.25] |

Rolling windows of 64 columns (`win_64`):

| n | kernel | naive C | speedup | NumPy | speedup |
|---|---|---|---|---|---|
| 16 | 1.3 ns | 2.1 ns | 1.59x [1.59 – 1.59] | 217.6 ns | 165x [165 – 165] |
| 64 | 8.9 ns | 44.6 ns | 5.01x [5.01 – 5.02] | 4.2 us | 471x [470 – 472] |
| 256 | 700.5 ns | 3.2 us | 4.55x [4.53 – 4.55] | 8.2 us | 11.7x [11.63 – 11.68] |
| 1,024 | 3.3 us | 15.3 us | 4.62x [4.59 – 4.63] | 23.3 us | 7.06x [7.01 – 7.10] |
| 4,096 | 14.5 us | 66.3 us | 4.57x [4.57 – 4.58] | 83.6 us | 5.76x [5.75 – 5.78] |
| 16,384 | 59.8 us | 270.2 us | 4.52x [4.52 – 4.52] | 326.4 us | 5.46x [5.45 – 5.47] |
| 65,536 | 235.7 us | 1.06 ms | 4.48x [4.47 – 4.50] | 1.27 ms | 5.38x [5.35 – 5.41] |
| 262,144 | 953.4 us | 4.27 ms | 4.48x [4.41 – 4.53] | 5.08 ms | 5.32x [5.24 – 5.38] |
| 1,048,576 | 3.91 ms | 17.52 ms | 4.48x [4.47 – 4.52] | 20.50 ms | 5.24x [5.23 – 5.28] |
| 4,194,304 | 15.39 ms | 70.04 ms | 4.55x [4.51 – 4.59] | 80.92 ms | 5.26x [5.22 – 5.31] |
| 16,777,216 | 61.88 ms | 280.69 ms | 4.54x [4.51 – 4.55] | 325.87 ms | 5.27x [5.24 – 5.28] |
| overall | | | 4.16x [4.15 – 4.17] | | 12.1x [12.11 – 12.15] |

With the output 16 bytes behind the input (the second table of `run`), the kernel is 1.03x [1.03 – 1.03] the speed of the output placed clear, so the placement costs nothing.

Where the time goes: in the first-level cache the fast pass runs at about 0.06 ns per element, near three vector loads a cycle, which is this core's limit; rolling windows (whose rows overlap, so the matrix stays in the caches) run there at every size. A matrix in the second-level cache runs at about 0.1 ns per element, one larger than the caches at about 0.13 to 0.15 ns. Under 256 elements a call is a few rows, and the fixed costs (two `udiv`, two reads of FPSR, a pass over `out` looking for results the exact pass must redo) are most of it.
