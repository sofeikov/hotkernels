# nanmax_cols_f64 attempts (arm64)

Siblings (see [Families](../../README.md#families)): `nanmin_cols_f64` (the other direction). After a kept change, check whether it carries to each.

Attempt 1 is the naive C, which shipped on ARM64 until the assembly beside this log ([issue 212](https://github.com/sofeikov/hotkernels/issues/212)). It carries 32 columns at once, a row at a time, which keeps bottleneck's order within each column and lets clang make vector code of the row: three operations per vector (compare, select, and an OR for the "found" flag).

Attempts 2 on are assembly, all on the Apple M1 Pro (macOS), native, with other jobs on the machine: the load average is given with each figure. The kernel is [nanmin_cols_f64's](../../nanmin_cols_f64/arm64/attempts.md) with every comparison reversed, and was tuned there: its log has the attempts that led to it, the rejected ones included. Here the first version and the last were judged again: a fast pass of one `fmaxnm` per vector, and an exact pass (`fcmge` and `bit`, bottleneck's test) for the few results `fmaxnm` cannot give.

## 1. The naive C: 32 columns at a time, a row at a time

- **Idea:** bottleneck reduces one column at a time, each addition (or comparison) waiting for the one before. Carry 32 columns together, one accumulator each, and walk the rows in order: each column keeps bottleneck's order, so the result is the same bits, and the 32 operations of a row are independent, so clang makes NEON code of them.
- **check:** pass (`--unlocked`: the spec is not on `main`)
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** from Python at 252 × 4,789 against bottleneck's own call, best of 15, Apple M1 Pro at a load average of 14: see [docs/kernel-findings.md](../../../docs/kernel-findings.md#bottlenecks-nan-aware-reductions).

## 2. First assembly: nanmin_cols_f64's attempt 2 with the comparison reversed

- **Idea:** the kernel of [nanmin's attempt 2](../../nanmin_cols_f64/arm64/attempts.md#2-first-assembly-blocks-of-up-to-32-columns-in-registers-tiles-of-rows-no-found-flag): blocks of up to 32 columns in registers, `fcmge` (v >= extreme) and `bit` per vector, no "found" flag (a column at -inf is read again at the end), tiles of 32 KB. Taken first so that nanmin's fast pass is judged again here, against it.
- **check:** pass; a fuzz of my own against bottleneck (20,000 matrices of 1 to 79 columns, steps 1, `cols`, `cols + 3` and `2 cols + 1`, zeros of both signs, quiet and signalling NaNs of both signs, infinities): no difference.
- **compare:** none (first version). `run` at a load average of 7 to 19: 2.77x [2.76 – 2.77] over the naive C, 11.3x over NumPy. Default (37 columns) 3.25x, C-ordered 64 columns 2.31x, rolling windows 2.82x: nanmin's figures.
- **Kept:** yes

## 3. nanmin_cols_f64's kernel as of its attempt 13, with the comparisons reversed

- **Idea:** everything nanmin kept, in one step: a fast pass of `fmaxnm` from row 0, an exact pass for the blocks whose result is +0.0 (`fmaxnm` takes +0.0 as above -0.0 in either order, where bottleneck keeps the last zero), -inf or NaN, FPSR read for a signalling NaN, tiles of 64 KB up to a 16 MB matrix and of 16 KB with `ldnp` beyond, the exact pass alone under 128 elements, one row as a copy. Made from nanmin's `kernel.s` by a script that swaps the operands of every `fcmge` and `fcmp` against the start value, `fminnm` for `fmaxnm`, `fmax` and `fmaxp` for `fmin` and `fminp` in the checks, -inf for +inf and +0.0 for -0.0.
- **check:** pass; the fuzz of attempt 2, a check of my own on matrices larger than 16 MB (37, 64, 100, 5,000 and 3 columns, NaN, zeros of both signs, a signalling NaN), and calls with FPSR.IOC set on entry (3,000 matrices: right results, IOC still set after): no difference.
- **compare:** significantly faster, 1.360x [1.338 – 1.382], load average 19 to 25. Rolling windows 1.48x, default 1.31x, C-ordered 64 columns 1.30x; one row 1.8x to 2.0x.
- **Kept:** yes

## Final result (after attempt 3)

`uv run judge run nanmax_cols_f64` at a load average of 7.0 falling to 6.8: check PASS (158,874 cases). Overall 3.79x [3.78 – 3.79] over the naive C and 16.1x [16.03 – 16.09] over NumPy's `np.nanmax(view, axis=0)` across the three timed scalar sets: nanmin's figures.

Default scalar set (37 columns, C-ordered):

| n | kernel | naive C | speedup | NumPy | speedup |
|---|---|---|---|---|---|
| 16 | 1.3 ns | 2.1 ns | 1.61x [1.60 – 1.62] | 205.2 ns | 160x [158 – 161] |
| 64 | 5.9 ns | 39.0 ns | 6.62x [6.57 – 6.73] | 4.1 us | 705x [698 – 716] |
| 256 | 21.8 ns | 129.9 ns | 5.95x [5.95 – 5.96] | 4.3 us | 199x [198 – 202] |
| 1,024 | 76.5 ns | 388.8 ns | 5.08x [5.08 – 5.10] | 4.8 us | 63.0x [62.52 – 63.55] |
| 4,096 | 292.3 ns | 1.5 us | 5.01x [5.00 – 5.01] | 6.2 us | 21.2x [21.03 – 21.49] |
| 16,384 | 1.1 us | 5.7 us | 4.98x [4.97 – 4.99] | 12.1 us | 10.6x [10.54 – 10.74] |
| 65,536 | 7.5 us | 23.1 us | 3.08x [3.06 – 3.11] | 33.5 us | 4.46x [4.44 – 4.51] |
| 262,144 | 28.6 us | 89.5 us | 3.12x [3.10 – 3.15] | 118.0 us | 4.12x [4.09 – 4.16] |
| 1,048,576 | 124.2 us | 391.2 us | 3.15x [3.11 – 3.17] | 463.6 us | 3.73x [3.70 – 3.76] |
| 4,194,304 | 550.4 us | 3.10 ms | 5.63x [5.48 – 5.80] | 1.80 ms | 3.27x [3.24 – 3.28] |
| 16,777,216 | 2.58 ms | 16.14 ms | 6.25x [6.14 – 6.38] | 7.32 ms | 2.84x [2.79 – 2.90] |
| overall | | | 4.27x [4.25 – 4.29] | | 20.0x [19.92 – 20.05] |

64 columns, C-ordered (`c_64`):

| n | kernel | naive C | speedup | NumPy | speedup |
|---|---|---|---|---|---|
| 16 | 1.3 ns | 2.1 ns | 1.60x [1.59 – 1.61] | 206.9 ns | 157x [157 – 159] |
| 64 | 8.7 ns | 43.7 ns | 5.02x [4.98 – 5.10] | 4.1 us | 476x [472 – 483] |
| 256 | 25.9 ns | 89.8 ns | 3.47x [3.44 – 3.50] | 4.3 us | 166x [165 – 168] |
| 1,024 | 71.5 ns | 302.0 ns | 4.22x [4.21 – 4.27] | 4.7 us | 65.1x [64.84 – 65.97] |
| 4,096 | 232.8 ns | 1.1 us | 4.54x [4.51 – 4.57] | 5.6 us | 23.9x [23.66 – 24.01] |
| 16,384 | 948.4 ns | 4.2 us | 4.39x [4.37 – 4.41] | 9.9 us | 10.4x [10.36 – 10.52] |
| 65,536 | 6.5 us | 16.6 us | 2.55x [2.54 – 2.59] | 25.8 us | 3.97x [3.93 – 4.00] |
| 262,144 | 26.7 us | 67.4 us | 2.52x [2.50 – 2.55] | 88.4 us | 3.31x [3.30 – 3.35] |
| 1,048,576 | 128.8 us | 281.7 us | 2.19x [2.13 – 2.24] | 351.4 us | 2.73x [2.66 – 2.80] |
| 4,194,304 | 588.0 us | 1.53 ms | 2.60x [2.54 – 2.64] | 1.37 ms | 2.34x [2.29 – 2.38] |
| 16,777,216 | 2.60 ms | 6.44 ms | 2.48x [2.46 – 2.54] | 5.25 ms | 2.02x [2.00 – 2.06] |
| overall | | | 3.05x [3.04 – 3.07] | | 17.0x [16.95 – 17.08] |

Rolling windows of 64 columns (`win_64`):

| n | kernel | naive C | speedup | NumPy | speedup |
|---|---|---|---|---|---|
| 16 | 1.3 ns | 2.0 ns | 1.59x [1.59 – 1.60] | 201.7 ns | 158x [157 – 159] |
| 64 | 8.7 ns | 43.4 ns | 4.97x [4.91 – 5.02] | 4.1 us | 474x [467 – 478] |
| 256 | 691.6 ns | 3.1 us | 4.55x [4.49 – 4.61] | 8.3 us | 12.0x [11.82 – 12.13] |
| 1,024 | 3.4 us | 15.5 us | 4.62x [4.58 – 4.66] | 23.8 us | 7.07x [7.01 – 7.14] |
| 4,096 | 14.2 us | 64.9 us | 4.58x [4.51 – 4.61] | 83.4 us | 5.88x [5.80 – 5.91] |
| 16,384 | 58.9 us | 265.7 us | 4.51x [4.46 – 4.55] | 327.3 us | 5.56x [5.51 – 5.60] |
| 65,536 | 237.1 us | 1.08 ms | 4.54x [4.47 – 4.58] | 1.29 ms | 5.45x [5.37 – 5.50] |
| 262,144 | 973.2 us | 4.36 ms | 4.48x [4.47 – 4.50] | 5.17 ms | 5.31x [5.29 – 5.34] |
| 1,048,576 | 3.90 ms | 17.64 ms | 4.53x [4.49 – 4.57] | 20.52 ms | 5.27x [5.24 – 5.32] |
| 4,194,304 | 15.64 ms | 71.15 ms | 4.55x [4.52 – 4.56] | 82.54 ms | 5.28x [5.25 – 5.29] |
| 16,777,216 | 61.74 ms | 280.97 ms | 4.55x [4.54 – 4.56] | 325.29 ms | 5.27x [5.25 – 5.28] |
| overall | | | 4.16x [4.15 – 4.17] | | 12.2x [12.14 – 12.21] |

With the output 16 bytes behind the input (the second table of `run`), the kernel is 1.02x [1.01 – 1.02] the speed of the output placed clear.
