# interp_f64 attempts (x86_64)

All runs on an Intel Core i5-14600KF (Raptor Lake, performance core), Linux, pinned to one performance core by the judge.

**The attempt below was judged with `--unlocked`; the table under "Where it stands" is locked.** The reason was the reference, not the kernel: `naive.c` on `main` fused the multiply and the add, NumPy's x86-64 build does not, and the reference failed its own check on this architecture (issue 73). This kernel was written on top of the pull request that corrects `naive.c`, and with that file different from `main` the judge refuses a locked run. The correction has since been merged, `uv run judge run interp_f64 --record` was repeated locked on `main`, and its report is `results/interp_f64/x86_64-intel-r-core-tm-i5-14600kf.json`.

What the compiler does with the corrected `naive.c` (`clang -O3 -march=native`): one query at a time with a branching search. With 1,000 queries it takes 36 ns per query against 1,024 sample points and 139 ns against 1,048,576. NumPy takes 42 and 150.

## 1. The right-side search in step, then naive.c's cases without a branch

- **Idea:** two phases per chunk of queries, four queries per vector.
  - **The search** is `searchsorted_right_f64`'s as it stood after its x86-64 attempt 3: `half = (len + 1) / 2; if xp[lo + half - 1] <= v: lo += half; len -= half`, one `vgatherqpd` per four queries, up to 64 queries in step and 512 when `xp` does not fit the second-level cache, and `lo` kept in `out`. A NaN query compares false at every step and ends with 0.
  - **The values** follow naive.c's cases read backwards, each later one overriding the earlier by a blend: both of its expressions are computed with a real `vdivpd`, the second replacing the first where the first is a NaN, then `fp[j]` where that is still a NaN and `fp[j] == fp[j+1]`; then `fp[j]` where `v == xp[j]` or `v < xp[0]`; then `fp[n-1]` where `v >= xp[n-1]`; then `v` where `v` is a NaN. `j` is moved into `0 .. n-2` first so that the four gathers of `xp[j]`, `xp[j+1]`, `fp[j]` and `fp[j+1]` stay inside the arrays.
  - **The multiply and the add are two instructions,** each rounded, which is what NumPy does on x86-64 and the design said had to be established first. The ARM64 kernel fuses them, as NumPy does there.
  - A count that is not a multiple of four: the last four queries are done first and their values kept below the stack pointer, because the chunks overwrite `lo` with values. One to three queries take a scalar copy of naive.c. One sample point: every answer is `fp[0]`.
- **check:** pass, first time (157,062 cases, unlocked). The judge's correctness sweep stops at 65,537 sample points, below the size where the chunk grows to 512 queries, so that path was tested outside it, together with the two `searchsorted` kernels: 2,520 runs against the three reference C files, with 1 to 700,000 sample points on both sides of 262,144, 1 to 3,000 queries on both sides of 64 and 512, and queries that are random, sample points themselves, one unit in the last place either side of a sample point, NaN and the infinities; sample points with repeats and with infinities at the ends; infinite `fp` values, which make the first expression a NaN. Bit-identical in every run.
- **compare:** not run (first version). `run`, unlocked: 4.57x over naive C and 6.96x over NumPy overall; with 1,000 queries 8.16x and 9.89x.
- **Kept:** yes
- **Notes:** with 1,000 queries: 3.1 ns per query against 1,024 sample points, 14 ns against 1,048,576, 58 ns against 16,777,216. With 64 queries against 16,777,216 sample points the kernel is slower than NumPy (0.75x): the judge repeats the same 64 queries, so NumPy's branches are learnt and its probes are in the cache (see the `searchsorted_f64` log).

## Where it stood after attempt 1

The state before attempts 2 to 4, kept as it was written; the section at the end of this log replaces it.

Final `judge run`, locked, on `main` after the correction to the reference was merged (157,062 cases pass). The unlocked run it replaces read 4.57x over naive C and 6.96x over NumPy overall.

`random`:

| n | kernel | naive C | speedup [95%] | NumPy | speedup [95%] |
|---|---|---|---|---|---|
| 16 | 130.0 ns | 697.0 ns | 5.36x [5.32 – 5.46] | 1.3 us | 9.68x [9.65 – 9.82] |
| 64 | 153.6 ns | 1.2 us | 8.04x [8.01 – 8.05] | 1.9 us | 12.7x [12.6 – 12.7] |
| 256 | 178.7 ns | 514.6 ns | 2.88x [2.81 – 2.93] | 1.9 us | 10.5x [10.5 – 10.6] |
| 1,024 | 208.7 ns | 428.7 ns | 2.05x [2.05 – 2.06] | 1.2 us | 5.62x [5.62 – 5.63] |
| 4,096 | 209.1 ns | 490.4 ns | 2.35x [2.34 – 2.35] | 1.3 us | 6.09x [6.08 – 6.10] |
| 16,384 | 316.6 ns | 630.4 ns | 1.99x [1.99 – 1.99] | 1.5 us | 4.80x [4.80 – 4.81] |
| 65,536 | 339.4 ns | 830.1 ns | 2.45x [2.44 – 2.45] | 1.8 us | 5.21x [5.21 – 5.22] |
| 262,144 | 419.2 ns | 1.0 us | 2.48x [2.48 – 2.49] | 2.0 us | 4.71x [4.71 – 4.72] |
| 1,048,576 | 643.0 ns | 1.1 us | 1.71x [1.71 – 1.71] | 2.0 us | 3.14x [3.14 – 3.15] |
| 4,194,304 | 1.0 us | 1.7 us | 1.68x [1.53 – 1.72] | 2.1 us | 2.13x [1.91 – 2.17] |
| 16,777,216 | 3.1 us | 3.2 us | 1.06x [1.06 – 1.06] | 2.3 us | 0.75x [0.75 – 0.75] |
| overall |  |  | 2.48x [2.46 – 2.49] |  | 4.72x [4.68 – 4.74] |

`random, scalars=many`:

| n | kernel | naive C | speedup [95%] | NumPy | speedup [95%] |
|---|---|---|---|---|---|
| 16 | 2.0 us | 9.4 us | 4.76x [4.70 – 4.83] | 11.0 us | 5.53x [5.49 – 5.56] |
| 64 | 2.3 us | 16.5 us | 7.11x [7.09 – 7.12] | 21.7 us | 9.38x [9.34 – 9.42] |
| 256 | 2.7 us | 23.7 us | 8.84x [8.83 – 8.85] | 32.3 us | 12.1x [12.0 – 12.1] |
| 1,024 | 3.0 us | 36.3 us | 12.0x [11.9 – 12.0] | 42.1 us | 14.0x [13.9 – 14.0] |
| 4,096 | 3.6 us | 28.4 us | 7.91x [7.87 – 7.96] | 43.0 us | 12.0x [12.0 – 12.1] |
| 16,384 | 4.8 us | 42.9 us | 9.03x [9.02 – 9.06] | 58.7 us | 12.4x [12.3 – 12.4] |
| 65,536 | 6.1 us | 57.2 us | 9.36x [9.34 – 9.38] | 72.2 us | 11.8x [11.8 – 11.9] |
| 262,144 | 9.1 us | 76.1 us | 8.37x [8.35 – 8.39] | 93.8 us | 10.3x [10.3 – 10.4] |
| 1,048,576 | 14.0 us | 116.1 us | 8.31x [8.27 – 8.36] | 148.7 us | 10.6x [10.6 – 10.7] |
| 4,194,304 | 34.0 us | 234.6 us | 6.90x [6.79 – 7.00] | 238.1 us | 7.00x [6.77 – 7.14] |
| 16,777,216 | 58.1 us | 443.7 us | 7.64x [7.60 – 7.70] | 328.1 us | 5.65x [5.61 – 5.70] |
| overall |  |  | 8.02x [8.00 – 8.04] |  | 9.63x [9.61 – 9.66] |

All distributions: 4.46x [4.44 – 4.47] over naive C, 6.75x [6.71 – 6.76] over NumPy

With the output 16 bytes behind the queries (64 queries; the judge times this placement on that set only), against the same kernel with the output clear:

`random`:

| n | kernel | apart | speedup [95%] | naive C | speedup [95%] |
|---|---|---|---|---|---|
| 4,096 | 210.8 ns | 209.9 ns | 1.00x [0.99 – 1.00] | 490.1 ns | 2.32x [2.32 – 2.33] |
| 16,384 | 352.3 ns | 267.2 ns | 0.76x [0.76 – 0.76] | 642.3 ns | 1.82x [1.82 – 1.82] |
| 65,536 | 340.0 ns | 338.5 ns | 1.00x [0.99 – 1.00] | 825.2 ns | 2.43x [2.43 – 2.43] |
| 262,144 | 475.4 ns | 375.4 ns | 0.79x [0.79 – 0.79] | 1.0 us | 2.10x [2.10 – 2.11] |
| 1,048,576 | 663.4 ns | 664.6 ns | 1.00x [1.00 – 1.00] | 1.1 us | 1.67x [1.67 – 1.68] |
| 4,194,304 | 1.7 us | 1.5 us | 0.89x [0.89 – 0.89] | 1.8 us | 1.10x [1.10 – 1.10] |
| 16,777,216 | 3.0 us | 2.6 us | 0.88x [0.85 – 0.92] | 3.2 us | 1.08x [1.05 – 1.12] |
| overall |  |  | 0.90x [0.89 – 0.90] |  | 1.71x [1.70 – 1.72] |

The kernel is slower at that placement: 0.90x overall, 0.76x and 0.79x at 16,384 and 262,144 sample points and level at 4,096, 65,536 and 1,048,576. It keeps each search's position in `out` and reads the queries again for every step, so a store to `out` can be taken for a store to the queries about to be loaded. Nothing was tried against it. It stays 1.71x over the naive C there.

What holds it: the search, as in `searchsorted_f64`: a gather every two to three cycles inside the caches, the misses beyond. The values cost about five cycles per query on top: four gathers, and a `vdivpd` that takes eight cycles for four queries.

The candidates the design lists for this family (`docs/x86-64-design.md`):

| Candidate | Outcome |
|---|---|
| `vgatherqpd` loads four probes in one instruction | Kept, for the search and for the four values the interpolation needs |
| Scalar loads with `cmov`, sixteen or more interleaved | Kept for one to three queries only |
| `interp` divides four per vector with `vdivpd` | Kept |
| NumPy's x86-64 build may not fuse the multiply and the add, and the kernel has to do whatever NumPy does | It does not fuse (issue 73: 6,131 of 6,131 differing cases match the unfused form). The kernel does not either. The shared reference did, and was corrected in a pull request of its own, merged before the final run |
| Gathers are slow on older AMD processors and on Intel processors with the gather mitigation | Used in every path from four queries up. Untested elsewhere |
| An output just behind the input | Slower there by 0.90x overall with 64 queries (table above); no path was written for it |

**What differs from the ARM64 kernel for a caller.**

- **The rounding of the last step** is the platform's NumPy's: two roundings here, one on ARM64. Results on the two architectures can differ in the last bit, as NumPy's own do.
- **No narrower path for a few queries** (issue 39): one to three are done one at a time, four and more as a thousand are.
- **No limit of 2^32 sample points:** positions are 64-bit throughout.
- **`out` is working storage during the call,** and the sample points must hold no NaN, as on ARM64.

Left untried: the two `xp` values and the two `fp` values of a query loaded as pairs in place of four gathers; skipping the second expression, which is only needed when the first is a NaN.

## Few queries: the timed 15-query set

Issue 431 made the spec time 15 queries (`k15`). Before attempt 2 that call took the general path: the last four queries first, searched and valued in registers, then one chunk of three vectors whose positions live in `out`, each searched to the end in turn. The `k15` table of `judge run` on the kernel of attempt 1 (locked, `main` at d888bcd):

| n | kernel | naive C | speedup [95%] | NumPy | speedup [95%] |
|---|---|---|---|---|---|
| 16 | 62.9 ns | 49.1 ns | 0.78x [0.78 – 0.78] | 560.0 ns | 8.90x [8.89 – 8.90] |
| 64 | 83.7 ns | 67.9 ns | 0.81x [0.81 – 0.81] | 596.3 ns | 7.13x [7.12 – 7.13] |
| 256 | 102.6 ns | 84.6 ns | 0.82x [0.82 – 0.82] | 623.4 ns | 6.08x [6.07 – 6.08] |
| 1,024 | 117.2 ns | 97.1 ns | 0.83x [0.83 – 0.83] | 649.4 ns | 5.54x [5.54 – 5.54] |
| 4,096 | 147.8 ns | 114.7 ns | 0.78x [0.78 – 0.78] | 653.8 ns | 4.42x [4.42 – 4.43] |
| 16,384 | 196.0 ns | 141.3 ns | 0.72x [0.72 – 0.72] | 692.6 ns | 3.53x [3.53 – 3.54] |
| 65,536 | 246.5 ns | 175.3 ns | 0.71x [0.71 – 0.71] | 743.8 ns | 3.02x [3.02 – 3.02] |
| 262,144 | 310.2 ns | 222.4 ns | 0.72x [0.72 – 0.72] | 777.4 ns | 2.51x [2.50 – 2.51] |
| 1,048,576 | 395.7 ns | 242.0 ns | 0.61x [0.61 – 0.61] | 776.6 ns | 1.96x [1.96 – 1.97] |
| 4,194,304 | 545.0 ns | 293.2 ns | 0.54x [0.54 – 0.54] | 809.2 ns | 1.48x [1.48 – 1.49] |
| 16,777,216 | 648.0 ns | 370.6 ns | 0.57x [0.57 – 0.57] | 838.5 ns | 1.29x [1.29 – 1.30] |
| overall | | | 0.71x [0.71 – 0.71] | | 3.50x [3.49 – 3.50] |
The kernel lost to the naive C at every size. The judge repeats the same 15 queries (one input in the timing pool from 4,096 elements), so the naive C's branches are learnt; the kernel paid the gather chain of a search step, about 26 cycles, twice over, and a store and a load of the positions per step for twelve of the queries. See attempts 4 to 6 of the `searchsorted_f64` log, which met the same table first.

## 2. Four to sixteen queries in registers, the first three steps without a gather

- **Idea:** what `searchsorted_f64` kept in its attempts 4 and 6, with this kernel's `<=`. Vector i holds the queries from `min(4i, queries - 4)`; the four are searched together with their positions in registers. From n = 4 the first three steps compare every query with the seven elements their probes can be (`xp[h1-1]`; `xp[h2-1]`, `xp[h1+h2-1]`; four for the third step) and blends pick the compares the search would have made, so the result is the sequential search's for any data; n = 2 and 3 take a broadcast step and gathers. Then the values, vector by vector, with the same code as the chunked path (now a macro): the positions of vectors 1 to 3 wait below the stack pointer, so a store of one vector's values, which may overlap the next vector, never overwrites a position still to be read. A query in two vectors gets the same value twice.
- **check:** pass, 217,466 cases
- **compare:** significantly faster, 1.185x [1.183 – 1.188]; `k15` 1.67x [1.66 – 1.68], from 1.48x at 1,024 sample points to 1.88x at 4,194,304; the default and `many` sets 1.00x. (Load average 2.1 by the judge; the processor was otherwise idle.)

  | n | old | new | speedup |
  |---|---|---|---|
  | 16 | 64.0 ns | 42.8 ns | 1.49x |
  | 1,024 | 117.3 ns | 79.4 ns | 1.48x |
  | 65,536 | 250.5 ns | 140.0 ns | 1.79x |
  | 262,144 | 311.9 ns | 168.4 ns | 1.86x |
  | 1,048,576 | 402.2 ns | 226.2 ns | 1.79x |
  | 16,777,216 | 648.3 ns | 356.5 ns | 1.83x |

- **Kept:** yes

## 3. The values' four elements loaded as pairs in place of four gathers

- **Idea:** left untried by attempt 1. `xp[j]` and `xp[j+1]` are adjacent, and so are `fp[j]` and `fp[j+1]`: the four `j` of a vector are taken into two general registers (`vmovq`, `vpextrq`, `vextracti128`), each pair is one 16-byte load, pairs 0 and 2 go into one register and 1 and 3 into another (`vinsertf128` from memory), and `vunpcklpd`/`vunpckhpd` give the four vectors. Eight loads and four inserts in place of four gathers of about seven micro-ops each, and a shorter chain to the division. `j` lies in `0 .. n-2`, so every pair is inside the arrays. Used in both value paths, through the macro.
- **check:** pass, 216,150 cases
- **compare:** significantly faster, 1.018x [1.016 – 1.019]; every set 1.02x overall, from 1.06x at 16 sample points down to level from 1,048,576, where the misses of the search dominate.
- **Kept:** yes
- **Notes:** the last four queries of a count that is not a multiple of four, in the chunked path, keep their four gathers: no timed set has such a count there.

## 4. The fallbacks behind a branch, the three overrides as one blend

- **Idea:** left untried by attempt 1. After the first expression the values ran through five blends and three compares in a row: the second expression where the first is a NaN, `fp[j]` where that is still a NaN and `fp[j] == fp[j+1]`, then `fp[j]`, `fp[j+1]` and `v` for naive.c's earlier cases. The fallbacks are needed only where the first expression is a NaN, which ordinary data never gives, so they now sit behind a branch on `vptest` of that mask, predicted not taken. The last three blends become one: the value they would leave, `v` where `v` is a NaN, else `fp[j+1]` where `lo == n`, else `fp[j]`, is chosen before the expression is done, and one blend puts it where `v == xp[j]`, `lo == 0` (which a NaN query has) or `lo == n`. Same results in the same order of precedence; one blend left on the chain after the expression in place of five.
- **check:** pass, 212,181 cases. The branch is taken where `fp` has infinities next to each other or of both signs (`inf - inf`); the judge gives `fp` such values (`inf_mix`, `posinf_at`). Checked outside the judge as well: 3,000 calls against `np.interp` with a fifth of `fp` infinite, 2,945 of which take the branch, all equal to NumPy's results.
- **compare:** significantly faster, 1.062x [1.060 – 1.063]; the default set 1.06x, `k15` 1.05x, `many` 1.07x, each from about 1.15x at 16 sample points to level at 16,777,216.

  | n | old | new | speedup |
  |---|---|---|---|
  | 16, `k15` | 40.4 ns | 36.0 ns | 1.12x |
  | 1,024, `k15` | 78.0 ns | 73.7 ns | 1.06x |
  | 1,048,576, `k15` | 225.0 ns | 220.7 ns | 1.02x |
  | 16, `many` | 1.9 us | 1.6 us | 1.16x |
  | 1,024, `many` | 2.9 us | 2.7 us | 1.10x |

- **Kept:** yes
- **Notes:** the last four queries of the chunked path keep the old tail; no timed set reaches them.

## Where it stands

Four attempts, all kept. Final `judge run --record`, locked, on 8 December 2026 at a load average of 2.2 (the processor otherwise idle; the judge flagged the run as noisy for the load average). The report is `results/interp_f64/x86_64-intel-r-core-tm-i5-14600kf.json`.

`random, scalars=k15`:

| n | kernel | naive C | speedup [95%] | NumPy | speedup [95%] |
|---|---|---|---|---|---|
| 16 | 35.5 ns | 50.0 ns | 1.41x [1.41 – 1.41] | 571.7 ns | 16.1x [16.07 – 16.10] |
| 64 | 49.6 ns | 69.2 ns | 1.40x [1.40 – 1.40] | 605.3 ns | 12.2x [12.19 – 12.23] |
| 256 | 64.7 ns | 85.9 ns | 1.33x [1.33 – 1.33] | 636.4 ns | 9.84x [9.83 – 9.85] |
| 1,024 | 73.8 ns | 97.2 ns | 1.32x [1.32 – 1.32] | 648.4 ns | 8.79x [8.79 – 8.80] |
| 4,096 | 86.8 ns | 113.5 ns | 1.31x [1.31 – 1.31] | 652.0 ns | 7.51x [7.50 – 7.51] |
| 16,384 | 108.6 ns | 141.3 ns | 1.30x [1.30 – 1.30] | 686.5 ns | 6.32x [6.32 – 6.34] |
| 65,536 | 134.4 ns | 178.7 ns | 1.33x [1.33 – 1.33] | 745.0 ns | 5.54x [5.54 – 5.56] |
| 262,144 | 162.5 ns | 226.4 ns | 1.39x [1.39 – 1.40] | 786.6 ns | 4.84x [4.83 – 4.85] |
| 1,048,576 | 217.0 ns | 236.9 ns | 1.09x [1.09 – 1.09] | 775.1 ns | 3.57x [3.57 – 3.57] |
| 4,194,304 | 274.0 ns | 289.4 ns | 1.06x [1.05 – 1.06] | 802.0 ns | 2.93x [2.91 – 2.93] |
| 16,777,216 | 355.9 ns | 371.3 ns | 1.04x [1.03 – 1.06] | 836.0 ns | 2.35x [2.33 – 2.39] |
| overall | | | 1.26x [1.26 – 1.27] | | 6.21x [6.21 – 6.22] |

`random`:

| n | kernel | naive C | speedup [95%] | NumPy | speedup [95%] |
|---|---|---|---|---|---|
| 16 | 107.3 ns | 713.6 ns | 6.65x [6.56 – 6.75] | 1.3 us | 11.7x [11.65 – 11.75] |
| 64 | 131.5 ns | 1.2 us | 9.26x [9.24 – 9.28] | 2.0 us | 14.9x [14.86 – 14.92] |
| 256 | 158.4 ns | 543.8 ns | 3.43x [3.38 – 3.48] | 1.9 us | 12.1x [12.04 – 12.12] |
| 1,024 | 172.9 ns | 428.2 ns | 2.48x [2.47 – 2.48] | 1.2 us | 6.78x [6.78 – 6.79] |
| 4,096 | 188.0 ns | 490.9 ns | 2.61x [2.61 – 2.61] | 1.3 us | 6.83x [6.82 – 6.83] |
| 16,384 | 245.6 ns | 640.8 ns | 2.61x [2.61 – 2.61] | 1.5 us | 6.30x [6.30 – 6.31] |
| 65,536 | 314.7 ns | 830.3 ns | 2.64x [2.64 – 2.64] | 1.8 us | 5.62x [5.62 – 5.62] |
| 262,144 | 392.3 ns | 1.0 us | 2.66x [2.66 – 2.66] | 2.0 us | 5.06x [5.05 – 5.06] |
| 1,048,576 | 622.9 ns | 1.1 us | 1.78x [1.77 – 1.78] | 2.0 us | 3.20x [3.19 – 3.21] |
| 4,194,304 | 1.0 us | 1.5 us | 1.51x [1.43 – 1.55] | 2.1 us | 2.10x [2.04 – 2.16] |
| 16,777,216 | 2.7 us | 3.9 us | 1.44x [1.42 – 1.49] | 2.3 us | 0.83x [0.83 – 0.87] |
| overall | | | 2.84x [2.82 – 2.85] | | 5.33x [5.31 – 5.35] |

`random, scalars=many`: 9.47x [9.45 – 9.49] over the naive C, 11.4x [11.39 – 11.45] over NumPy (attempt 1: 8.02x and 9.63x); 11.7x over NumPy at 1,048,576. All three sets: 3.24x [3.23 – 3.24] over the naive C, 7.23x [7.22 – 7.24] over NumPy.

With the output 16 bytes behind the queries (64 queries), against the same kernel with the output clear: 1.01x overall, 0.98x to 1.08x at every size, where attempt 1 read 0.90x. Nothing was aimed at it; the values phase of attempts 3 and 4 is shorter, which leaves less time for a store to `out` to be taken for a store to the queries.

What holds it: the search, as in `searchsorted_f64`; the values cost two pair loads per array and query, the division, and one blend after it.

**What differs from the ARM64 kernel for a caller.**

- **The rounding of the last step** is the platform's NumPy's: two roundings here, one on ARM64. Results on the two architectures can differ in the last bit, as NumPy's own do.
- **Few queries:** one to three are done one at a time, with no padded group; four to sixteen are four vectors in registers, the last starting at `queries - 4`. Seventeen and more go through the chunks.
- **No limit of 2^32 sample points:** positions are 64-bit throughout.
- **`out` is working storage during the call** when there are more than sixteen queries, and the sample points must hold no NaN, as on ARM64.

Left untried: the last four queries of the chunked path still use four gathers and the old blends, since no timed set has a count there that is not a multiple of four; a padded vector for one to three queries, which no timed set reaches.
