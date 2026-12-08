# maskfill_f64 attempts (x86_64)

All runs on an Intel Core i5-14600KF (Raptor Lake, performance core, 48 KB first-level and 2 MB second-level cache per core, 24 MB third-level cache shared), Linux, locked, pinned to one performance core by the judge.

What the compiler does with `naive.c` (`clang -O3 -march=native`): a branch per element. With half selected at random it is mispredicted half the time, 2.4 ns per element at 65,536; with 5% selected it is 0.12 ns per element. NumPy takes 3.0 ns per element at 1,048,576 with half selected.

## 1. Baseline: widen four mask bytes, blend and store back

- **Idea:** the ARM64 kernel's scheme, four elements per step. `vpmovsxbq` widens four mask bytes to four 64-bit lanes, `vpcmpeqq` against zero makes the lane mask, and the four elements are loaded, combined with the value by `vpand`, `vpandn` and `vpor`, and stored back. An element that is not selected is rewritten with its own bits. The value's bits are only ever copied. A mask byte is true when it is not zero. The last 1 to 3 elements take a scalar loop with a branch.
- **check:** pass
- **compare:** not run (first version). `run`: 2.80x over naive C overall (half_selected 5.84x, few_selected 1.34x), 11.6x over NumPy.
- **Kept:** yes
- **Notes:** 0.10 ns per element from 1,024 to 65,536, whatever the mask. `vblendvpd` was not used for the blend: measured on this core it runs once per cycle, and three logical instructions run three per cycle.

## 2. Blocks with at most four selected elements are stored one by one, with no load

- **Idea:** the mask bits of 32 elements come from one `vpcmpeqb` and one `vpmovmskb`. A block with at most four set bits is not blended: `tzcnt` and `blsr` take the positions out, and the value is stored to each, a fixed four stores. `tzcnt` sets the carry flag when no bit is left, and a `cmovnc` then leaves the store address where it was, so the extra stores write the value to a selected element a second time, or, in a block with no bit at all, to eight bytes below the stack pointer. No element is loaded, and a cache line with no selected element is not touched.
- **check:** pass
- **compare:** significantly faster, 1.366x [1.349 – 1.384]
- **Kept:** yes
- **Notes:** few_selected 1.92x (2.05x at 64, 2.4x at 1,024, 2.0x at 65,536, 1.6x at 1,048,576, 1.44x at 16,777,216). half_selected 0.97x: 0.93x to 0.96x up to 1,024 for the count and the branch each block now pays, nothing from 65,536. In sparse blocks no unselected element is written, but dense blocks still rewrite them, so the caller's constraint is unchanged.

## 3. The design's candidate: a masked store in place of the blend (`vmaskmovpd`)

- **Idea:** `vpmovzxbq`, a subtraction from zero to put the selection in the sign bit, and `vmaskmovpd`. Three instructions per four elements, no load of x, and unselected elements are not written at all.
- **check:** pass
- **compare:** significantly faster, 1.062x [1.058 – 1.065]
- **Kept:** no. Not mine to keep: it removes a caveat the ARM64 kernel has (decision 1 in `docs/kernel-findings.md`, the rewrite of unselected elements) and would make the binding's constraint differ by architecture. Reported for a person to decide.
- **Notes:** the two halves of the result point opposite ways. half_selected: 1.55x at 64, 1.64x at 256, 1.63x at 1,024, 1.58x at 4,096, then **0.86x at 65,536, 0.87x at 1,048,576** and 0.94x at 16,777,216. few_selected: 1.00x to 1.03x, since sparse blocks do not reach this code. Without the load of x nothing announces to the processor which lines the stores are about to need, so beyond the first-level cache each masked store waits for its line. A prefetch for the store's lines was not tried, the variant not being a candidate to keep. Masked stores are also reported slow on some AMD processors (open issue 4 of the design), untested here.

## 4. Lane masks of a dense block from its byte mask, stored below the stack pointer

- **Idea:** the block's `vpcmpeqb` result is 0xff where an element stays. Stored below the stack pointer and read back four bytes at a time with `vpmovsxbq`, it gives the lane mask in one vector instruction and not two.
- **check:** pass
- **compare:** no significant difference, 1.001x [0.988 – 1.013]
- **Kept:** no
- **Notes:** half_selected 0.91x at 4,096 and 0.93x at 65,536, 1.22x at 16.

## 5. Lane masks of a dense block from a 16-entry table

- **Idea:** the dense block's mask bits are already in a general register. Four bits index a table of 16 lane masks (512 bytes), so the mask is one load with no vector instruction, and a group is `vpandn` with the elements, `vpand` with the value, `vpor` and the store.
- **check:** pass (after one failure: the table's base register was also the sparse path's store address)
- **compare:** significantly faster, 1.021x [1.020 – 1.023]
- **Kept:** yes
- **Notes:** half_selected 1.05x to 1.08x up to 1,024, 1.04x at 65,536, nothing at 4,096 or from 1,048,576. No size slower.

## 6. Bring the blocks to a 32-byte boundary

- **Idea:** every load and every store of the blend straddles two cache lines at every second group when x starts 16 bytes into a line, which it usually does. A micro-benchmark outside the judge puts that at 15% (0.094 against 0.111 ns per element at 1,024 and at 65,536). Up to three elements are done one at a time with `cmovne` first.
- **check:** pass
- **compare:** no significant difference, 1.007x [0.998 – 1.016]
- **Kept:** no
- **Notes:** half_selected 1.05x (1.21x at 65,536, 1.06x at 1,024, nothing at 4,096 or 1,048,576), few_selected 0.97x (0.82x at 64, 0.90x at 256): the sparse path has no load to align and pays for the head.

## 7. The masked store, adopted ([issue 70](https://github.com/sofeikov/hotkernels/issues/70))

- **Idea:** attempt 3, now that a person has decided to take it: unselected elements are never written, so the caller's constraint of decision 1 in `docs/kernel-findings.md` does not hold on x86-64. Dense blocks take their lane masks from the table of attempt 5, so a group is one load of the table and one `vmaskmovpd`, with no load of x. The sparse block is kept: it writes only selected elements already. Groups of four after the blocks take `vpmovzxbq`, `vpcmpgtq` with zero and `vmaskmovpd`, and the last 1 to 3 elements of an array of four or more one masked store that ends at the end of x and overlaps the group before it. **Masked stores (`vmaskmovpd`) are used**: fast on this core, reported slow on some AMD processors (open issue 4 of the design), untested there.
- **check:** pass
- **compare:** significantly faster, 1.052x [1.048 – 1.055]
- **Kept:** yes
- **Notes:** half_selected 1.20x to 1.38x up to 4,096, then 0.84x at 16,384, 0.97x at 65,536, 0.80x at 262,144 and 0.88x to 0.94x from 1,048,576. few_selected 1.40x at 16 (the overlapping store in place of the scalar loop), level elsewhere.

## 8. Bring the masked stores to a 32-byte boundary

- **Idea:** the judge's x starts 16 bytes into a cache line, so every second masked store straddles two lines. One masked store does the first four elements, then x and mask move on by up to three elements to a 32-byte boundary of x, as `maskfill_f32` does. Attempt 6 rejected this for the blend; a masked store that straddles lines costs more than a plain one.
- **check:** pass
- **compare:** significantly faster, 1.018x [1.007 – 1.030]
- **Kept:** yes
- **Notes:** half_selected 1.44x at 16,384, 1.29x at 262,144, 1.14x at 1,048,576, 1.26x at 4,096, 0.93x at 256. few_selected 0.74x to 0.92x from 16 to 256 elements, which pay for the extra store and gain nothing, since the sparse block has no vector store to align.

## 9. Skip the alignment below 1,024 elements

- **Idea:** take back attempt 8's loss on short arrays with few selected.
- **check:** pass
- **compare:** no significant difference, 1.006x [0.997 – 1.015]
- **Kept:** no
- **Notes:** few_selected 1.23x at 64, but half_selected 0.90x at 16 and nothing anywhere else.

## 10. Prefetch the lines of x ahead of each dense block

- **Idea:** with no load of x, nothing asks for its lines before the masked stores need them (attempt 3's suspicion). Four `prefetcht0` per dense block, 1,024 bytes ahead.
- **check:** pass
- **compare:** no significant difference, 1.001x [0.997 – 1.004]
- **Kept:** no
- **Notes:** half_selected 1.11x at 4,194,304 and 1.12x at 16,777,216, 1.05x from 16,384 to 262,144, but 0.92x to 0.97x up to 4,096, where the lines are already in the first-level cache.

## 11. Prefetch only while 256 or more blocks are left

- **Idea:** attempt 10, with the prefetches skipped once fewer than 256 blocks (8,192 elements) remain. An array of up to 8,192 elements never prefetches, and the lines asked for are always inside x.
- **check:** pass
- **compare:** significantly faster, 1.002x [1.000 – 1.004]
- **Kept:** yes, by the rule, though the overall gain is at the edge of the interval
- **Notes:** half_selected 1.10x at 4,194,304 and 1.11x at 16,777,216, 1.04x to 1.05x at 65,536 and 262,144: the loss at large sizes that attempts 3 and 7 had is gone. 0.95x to 0.96x at 1,024 and 4,096 and 0.91x at 16, which never prefetch: the compare and branch per dense block. few_selected level.

## Where it stands

Final `judge run`, after attempt 11 (load average 1.3, with other judges running on other cores):

`half_selected`:

| n | kernel | naive C | speedup [95%] | NumPy | speedup [95%] |
|---|---|---|---|---|---|
| 16 | 2.8 ns | 7.0 ns | 2.49x [2.48 – 2.49] | 314.8 ns | 112x [112 – 112] |
| 64 | 6.6 ns | 22.4 ns | 3.40x [3.40 – 3.41] | 359.4 ns | 54.7x [54.60 – 54.71] |
| 256 | 20.9 ns | 85.7 ns | 4.09x [4.09 – 4.10] | 539.2 ns | 25.8x [25.74 – 25.80] |
| 1,024 | 77.3 ns | 337.2 ns | 4.36x [4.35 – 4.37] | 1.3 us | 17.4x [17.34 – 17.46] |
| 4,096 | 285.3 ns | 1.3 us | 4.60x [4.56 – 4.64] | 4.3 us | 15.0x [14.92 – 15.16] |
| 16,384 | 1.6 us | 5.9 us | 3.65x [3.62 – 3.67] | 40.5 us | 25.0x [24.97 – 25.02] |
| 65,536 | 6.3 us | 157.0 us | 24.8x [24.76 – 24.83] | 195.3 us | 30.8x [30.78 – 30.89] |
| 262,144 | 32.2 us | 659.8 us | 20.5x [20.41 – 20.56] | 797.0 us | 24.7x [24.66 – 24.82] |
| 1,048,576 | 171.5 us | 2.66 ms | 15.5x [15.43 – 15.51] | 3.22 ms | 18.8x [18.69 – 18.78] |
| 4,194,304 | 1.50 ms | 10.67 ms | 7.12x [7.04 – 7.33] | 12.85 ms | 8.59x [8.49 – 8.84] |
| 16,777,216 | 7.17 ms | 42.72 ms | 5.96x [5.92 – 5.98] | 51.74 ms | 7.21x [7.16 – 7.23] |
| overall |  |  | 6.48x [6.47 – 6.50] |  | 22.9x [22.87 – 22.97] |

`few_selected`:

| n | kernel | naive C | speedup [95%] | NumPy | speedup [95%] |
|---|---|---|---|---|---|
| 16 | 2.8 ns | 4.0 ns | 1.40x [1.39 – 1.41] | 259.2 ns | 91.3x [91.28 – 91.35] |
| 64 | 4.3 ns | 9.5 ns | 2.23x [2.23 – 2.24] | 305.4 ns | 71.7x [71.70 – 71.78] |
| 256 | 12.7 ns | 32.0 ns | 2.52x [2.48 – 2.53] | 353.3 ns | 27.8x [27.80 – 27.83] |
| 1,024 | 41.5 ns | 119.1 ns | 2.87x [2.84 – 2.93] | 592.3 ns | 14.3x [14.28 – 14.30] |
| 4,096 | 149.5 ns | 476.9 ns | 3.19x [3.17 – 3.22] | 1.4 us | 9.48x [9.47 – 9.49] |
| 16,384 | 857.1 ns | 2.0 us | 2.31x [2.30 – 2.31] | 4.6 us | 5.31x [5.31 – 5.31] |
| 65,536 | 3.1 us | 7.8 us | 2.52x [2.51 – 2.53] | 32.0 us | 10.3x [10.22 – 10.34] |
| 262,144 | 13.8 us | 100.0 us | 7.27x [7.23 – 7.30] | 182.3 us | 13.2x [13.20 – 13.30] |
| 1,048,576 | 104.4 us | 451.8 us | 4.33x [4.32 – 4.33] | 752.4 us | 7.21x [7.19 – 7.22] |
| 4,194,304 | 806.5 us | 1.83 ms | 2.27x [2.25 – 2.29] | 3.08 ms | 3.82x [3.78 – 3.84] |
| 16,777,216 | 4.97 ms | 7.47 ms | 1.50x [1.48 – 1.52] | 12.41 ms | 2.50x [2.46 – 2.52] |
| overall |  |  | 2.65x [2.64 – 2.66] |  | 12.6x [12.54 – 12.58] |

All distributions: 4.14x [4.14 – 4.15] over naive C, 17.0x [16.94 – 16.98] over NumPy.

Against the blend of attempt 5, the kernel before issue 70 (`uv run judge compare maskfill_f64 --against a71e579`): significantly faster, 1.052x [1.028 – 1.077]; half_selected 1.15x (1.17x to 1.47x from 64 to 16,384, level from 65,536 up), few_selected 0.96x (0.73x at 64, where the head of attempt 8 is not paid back, level from 16,384 up). The intervals of that run are wide: two other judges ran on other cores.

The kernel writes no buffer other than x, so the judge has no close-placement table for it.

What holds it:

- **It never writes an element the mask does not select,** in any path: masked stores in dense blocks and groups, single stores in sparse blocks. So on x86-64 the caller's constraint of decision 1 in `docs/kernel-findings.md` does not hold, and the binding runs it without the interpreter lock above its size threshold.
- **half_selected: one table load and one masked store per four elements,** 0.07 ns per element from 1,024 to 4,096, 0.10 at 16,384 to 65,536. From 4,194,304 up it is memory, as the blend was: the prefetch of attempt 11 keeps it level with the blend there.
- **few_selected:** the sparse block, unchanged.

The candidates the design lists for this kernel (`docs/x86-64-design.md`):

| Candidate | Outcome |
|---|---|
| `vmaskmovpd` stores only the selected elements | Kept (attempts 7, 8 and 11), after a person's decision in issue 70. First measured in attempt 3 |
| The same load, blend and store | Kept until issue 70 (attempts 1 and 5); replaced by the masked store |
| Masked loads and stores for leftover elements | The last 1 to 3 elements of an array of four or more by one masked store that overlaps the group before it (attempt 7); below four elements a scalar loop, since the mask bytes past n may not be read |
| Non-temporal stores | Not tried: a masked non-temporal store does not exist in AVX2 |
| Alignment of data | Rejected for the blend (attempt 6), kept for the masked store (attempt 8) |
| Alignment of code | The block loop starts on a 64-byte boundary. Not varied |
| Prefetch ahead of the stores | Kept for arrays of more than 8,192 elements (attempt 11) |
| An output just behind the input | Does not apply: one buffer |
| Instructions slow on other x86-64 processors | `vmaskmovpd` |

Left untried: a second sparse tier for blocks with five to eight selected elements (the judge times 5% and 50%, so `compare` could not see it); `prefetchw`, which asks for the line in the state a store needs, is outside x86-64-v3 as the judge assembles it.

Found here and worth trying on ARM64: nothing that removes the ARM64 caveat. ARM64 has no masked store in NEON; the rewrite stays there.
