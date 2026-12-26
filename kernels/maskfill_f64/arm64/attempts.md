# maskfill_f64 attempts (arm64)

Siblings: `maskfill_f32`, the same kernel but for the element's size since attempt 19.

All timings were taken with `--unlocked` (the spec was not on `main` yet) while
other agents were timing other kernels on the same machine, so intervals are
wider than usual.

**What the kernel writes.** Only the elements the mask selects, since attempt
18, and each of them once, since attempt 19 ([issue 674](https://github.com/sofeikov/hotkernels/issues/674)).
Attempts 1 to 17 loaded elements of `x`, blended in `value` and stored the
result back, so elements the mask did not select were written with their own
bits. The result was the same, but another process or thread that wrote one of
those elements at the same time could have its write undone, and `x` had to be
writable everywhere. The blend is not to come back, however much faster it is.

## 1. Scalar branch-free baseline

- **Idea:** simplest correct version: per element, load `x[i]`, `csel` between it and the value bits on the mask byte, store back. No data-dependent branch.
- **check:** pass
- **compare:** n/a (first version). `run`: 1.34x [1.31 – 1.35] overall vs naive C; half_selected 2.67x [2.58 – 2.71], few_selected 0.67x [0.65 – 0.68].
- **Kept:** yes
- **Notes:** about 0.33 ns per element at every size. Naive C mispredicts at half_selected only from 65,536 elements up (2.7 ns per element there; below that the predictor memorises the cycled inputs and it runs at 0.4 ns). At few_selected naive C runs at 0.17 ns per element, twice as fast as this scalar loop.

## 2. NEON blend, 16 elements per iteration

- **Idea:** load 16 mask bytes, `cmtst` to 0x00/0xFF, spread each pair of bytes over a 2x64-bit vector with one `tbl` per vector (eight index constants), `bsl` between the broadcast value and the loaded data, store back. Leftover handled by one overlapping final block of 16; n < 16 stays scalar.
- **check:** pass
- **compare:** significantly faster, 2.66x [2.64 – 2.69] (half_selected 2.73x, few_selected 2.58x)
- **Kept:** yes
- **Notes:** about 0.107 ns per element in L1 (5.5 cycles per 16 elements), the same for both distributions. 3.7x at 256, falling to 1.6–2.2x at 16M where memory speed takes over.

## 3. Skip blocks of 16 whose mask bytes are all zero

- **Idea:** load the 16 mask bytes as two 64-bit words first (`ldp x4, x5`), `orr` them, and `cbz` past the whole blend when nothing is selected. Saves eight loads and eight stores for 44% of the blocks at few_selected.
- **check:** pass
- **compare:** significantly faster overall, 1.04x [1.04 – 1.04], but not kept. half_selected 0.97x [0.96 – 0.97]; few_selected 1.12x [1.11 – 1.12], made of 1.12x–2.19x from 16 to 65,536 and 0.68x [0.67 – 0.69] at every size from 262,144 up.
- **Kept:** no
- **Notes:** rejected on judgement although the overall number passes the rule. The whole gain comes from sizes where the benchmark input is small enough for the branch predictor to memorise which blocks are empty (the same inputs are timed over and over). Where the pattern cannot be memorised (262,144 and larger) the skip branch mispredicts on about 44% of blocks and the kernel is 32% slower, even though it touches less memory; half_selected pays 3% for the test at every size. On masks seen for the first time the large-size numbers are the representative ones. The skip would be a real win for masks that are much sparser than 5% or clustered; the benchmark has no such distribution. To restore it: the four instructions above at the top of the loop plus a label before the pointer advance.

## 4. Unroll to 32 elements per iteration

- **Idea:** two blocks of 16 per iteration to halve the loop overhead (pointer advances, counter, branch); 16 to 31 elements handled by two overlapping blocks of 16.
- **check:** pass
- **compare:** significantly slower, 0.95x [0.94 – 0.95]
- **Kept:** no
- **Notes:** every size from 64 up is within 1% of the 16-per-iteration loop (0.98x–1.01x), so loop overhead is not what limits it. n=16 dropped to 0.53x because it now took the two-overlapping-blocks path, whose second block reloads data the first has just stored.

## 5. Software prefetch in the blend loop

- **Idea:** `prfm` two cache lines of `x` ahead of the loads, to help the sizes that do not fit in L1.
- **check:** not run (see notes)
- **compare:** not run through the judge. Timed in a private harness (min of 15, n = 1,024 / 65,536 / 4,194,304) for `pldl1keep`, `pstl1keep` and `pldl2keep` at distances 256, 512, 1,024 and 2,048 bytes: no variant beat the loop without prefetch at any size (0.105 / 0.155 / 0.179 ns per element without; 0.106 / 0.159–0.170 / 0.18–0.27 with).
- **Kept:** no
- **Notes:** the hardware prefetcher already follows the stream; the extra instructions only cost.

## 6. Where the blend loop's time goes; other orders of loads and stores

- **Idea:** find the limit of the blend loop by removing parts of it (private harness, n = 1,024, not judge runs), then try to schedule around it.
- **check:** not run (these variants are deliberately wrong or equivalent reorderings that were not kept)
- **compare:** not run through the judge. Per 1,024 elements: full loop 107 ns; without `tbl` 108; without `bsl` 108; without the stores 88; loads and stores only (no mask work) 103; stores only 81. Reorderings: half block at a time (load, blend, store, twice) 109; single `ldr`/`str` instead of pairs 109; four-register `ld1`/`st1` 145.
- **Kept:** no
- **Notes:** the loop is limited by memory operations, not by the mask work: eight 16-byte loads and eight 16-byte stores per 16 elements run at about three per cycle, and the stores alone at two per cycle. A blend that loads and stores every element cannot go below about 0.10 ns per element in L1 on this core. Going faster needs fewer loads and stores, which is attempt 7.

## 7. Sparse blocks: one store per 8 elements, no load, chosen per block

- **Idea:** read the 16 mask bytes as two 64-bit words. If each word has at most one byte set (`w & (w - 1) == 0` for both), do exactly two 8-byte stores of the value: `clz` gives the selected element's address, and a half with nothing selected repeats the store to the most recently selected element (a `csel` on the address, no branch). Nothing is loaded from `x` and unselected elements are not written. A block that fails the test starts a run of blended blocks that is not tested: 1 block, then 4, 16 and 64 while each run is followed directly by another failing block. After a run, blocks with no mask byte set are skipped until one is found to restart the address chain. The first block is always blended.
- **check:** pass (plus 3,000,000 random cases in a private fuzzer over densities 0 to 1, clustered masks and misaligned buffers: no failure)
- **compare:** significantly faster, 1.17x [1.16 – 1.19]. few_selected 1.38x [1.38 – 1.40]: 1.26x at 64, 1.45x–1.56x from 256 to 4,096, 2.55x at 16,384, 1.79x at 65,536, 1.41x at 262,144, 1.13x–1.14x at 1M and 4M, 1.05x at 16M; 0.97x at 16. half_selected 0.98x [0.98 – 1.01], not significant: 0.93x at 64, 0.97x at 16 and 256, within 2% above that.
- **Kept:** yes
- **Notes:** unlike attempt 3 this is faster at the large sizes too, where the per-block branch (taken for about 11% of blocks at 5% density) cannot be memorised. The sparse path is about 3.3 cycles per 16 elements against 5.5 for the blend. For the caller: on sparse blocks this path writes only selected elements, like the C loop; the store-back caveat at the top still applies to every blended block. It relies on mask bytes being exactly 0 or 1 (a byte such as 2 would give a wrong address in the sparse path), which is what the spec promises and what clang's code for the C loop also assumes.

## 8. Sparse path: two address chains, test with two branches, lone dense block blended in place

- **Idea:** three changes to the sparse-mode loop, measured together. (a) Give each half of the block its own "most recently selected" address (one for first halves, one for second halves, each kept with the bias its store uses), which removes the second pointer and shortens the carried dependency to one `csel`. (b) Test each half with `tst` + `b.ne` instead of two `and`, an `orr` and a `cbnz`. (c) When a block fails the test and does not directly follow a run, blend it in place and go straight back to testing, instead of going through the run set-up, the zero-block scan and the chain restart.
- **check:** pass (private fuzzer: 3,000,000 cases, no failure)
- **compare:** significantly faster, 1.04x [1.03 – 1.05]. few_selected 1.08x [1.07 – 1.08]: 1.04x–1.08x from 256 to 65,536, 1.27x at 262,144 and 1M, 1.09x at 4M, 0.97x at 64. half_selected 1.00x, no size significantly different.
- **Kept:** yes
- **Notes:** in a private harness (a) and (b) alone changed nothing measurable at 5% density (69.3 against 68.8 ns per 1,024); the gain is from (c). At 0.5% density the sparse loop runs at about 2.1 cycles per 16 elements; at 5% the 11% of blocks that fail the test cost far more than their share, which is why making them cheaper pays most where the branch mispredicts (262,144 and up).

## 9. Second sparse tier: up to two selected per half, four stores

- **Idea:** a block that fails the one-per-half test but has at most two selected in each half (`w & (w - 1)` has at most one bit left) gets four stores, to the highest (`clz`) and lowest (`rbit` + `clz`) selected element of each half, still without loading `x`. Only blocks with three or more in a half are blended. At 5% density that leaves 1.1% of blocks for the blend instead of 11%. A run of untested blended blocks now starts at the third block in a row that failed the first test (it was the second), so that two-per-half blocks do not immediately switch the loop to blending.
- **check:** pass (private fuzzer: 3,000,000 cases, no failure)
- **compare:** significantly faster, 1.01x [1.00 – 1.02]; repeated: 1.01x [1.00 – 1.02], also significant. few_selected 1.03x [1.03 – 1.04]: 1.02x–1.09x from 1,024 to 4M, but 0.96x at 256 and 0.98x at 64. half_selected 0.99x, not significant overall, 0.96x at 64.
- **Kept:** yes
- **Notes:** marginal. Two variants were measured in a private harness before this one, at n = 262,144 where the branches cannot be memorised, against the blend-only loop's 0.16 ns per element at every density. (a) Four-store tier with runs never started by two-per-half blocks: 0.077 at 5%, but 0.178–0.186 at 12–16% density, 12–16% worse than blending everything. (b) Runs started by the second failing block in a row, as before: no worse than the blend at any density, but only 0.081 at 5%. The kept rule (third in a row) gives 0.077 at 5%, 0.103 at 8%, 0.147 at 12% and 0.159–0.162 from 15% up, so it is never slower than the blend-only loop by more than noise. Attempt 8 measured the same way: 0.086 at 5%, 0.124–0.129 at 8%.

## 10. Software prefetch in the sparse loop

- **Idea:** the sparse path stores to only about 40% of the cache lines of `x`, in order but with gaps; prefetch two lines of `x` per block so the stores at 1M elements and more find their lines present.
- **check:** not run (see notes)
- **compare:** not run through the judge. Private harness at 5% density, ns per element at 4,096 / 262,144 / 1M / 4M: no prefetch 0.065 / 0.079 / 0.108 / 0.144; `pstl1keep` at 512 bytes 0.068 / 0.093 / 0.115 / 0.162; at 1,024 and 2,048 bytes, `pldl1keep` at 1,024 and `pstl2keep` at 2,048 and 4,096 all between those and 0.20 at 4M.
- **Kept:** no
- **Notes:** slower at every size and distance. Fetching every line costs more than the misses it hides, since most lines are never needed.

## 11. Test the first block before blending it

- **Idea:** the first block is always blended, so n = 16 never uses the sparse path and a dense n = 64 pays for a run of one block, a test and a second run. Test the first block's two mask words on entry instead: dense starts a run of four blocks at once, sparse goes straight to the tested loop.
- **check:** pass (private fuzzer: no failure)
- **compare:** significantly slower, 0.98x [0.97 – 0.99]. half_selected 0.96x [0.95 – 0.98]: 0.84x at 16, 1.04x at 64. few_selected 1.00x, not significant: 0.96x at 16 and at 64, 1.04x at 1,024.
- **Kept:** no
- **Notes:** at n = 16 the extra mask load, test and run set-up in front of the only block cost more than anything they save, and the entry branch is one more thing to mispredict when the judge cycles through 64 different small inputs.

## 12. Prefetch only the elements that will be stored, a few blocks ahead

- **Idea:** in the sparse loop, read the mask words of the block D blocks ahead, compute the address of each half's selected element the same way, and `prfum pstl1keep` it (an empty half prefetches its previous element, already in cache), so that only the lines that will be written are fetched early.
- **check:** not run (see notes)
- **compare:** not run through the judge: the experiment reads the mask past its end, so it was only timed in a private harness with padded buffers, at 5% density. ns per element at 4,096 / 262,144 / 1M / 4M / 16M: without 0.064 / 0.077 / 0.105 / 0.161 / 0.174; D = 4: 0.096 / 0.112 / 0.132 / 0.160 / 0.185; D = 8, 16 and 32 no better (0.095–0.098 / 0.106–0.110 / 0.129–0.137 / 0.166–0.206 / 0.182–0.202).
- **Kept:** no
- **Notes:** the 13 extra instructions per block cost 40–50% in cache and buy nothing at 4M and 16M. The large sizes are not waiting on late prefetches; a version gated on n would have had nothing to gain.

## 13. Align the two loop heads to 16 bytes

- **Idea:** `.p2align 4` before `Lrun` and `Lloop`.
- **check:** pass
- **compare:** no significant difference, 1.00x [0.99 – 1.02]
- **Kept:** no
- **Notes:** none.

## 14. Dirty mask bytes (domain change, issue 273): branch on `(x4 | x5) & 0xfe..fe` to blend loop

- **Idea:** accept any non-zero mask byte (2..255) as True. Check `(x4 | x5) & 0xfefefefefefefefe` in `Lfound` and `Lloop`, switching to a NEON `BLEND`-only loop `Ldirty` when a dirty byte is seen.
- **check:** pass (103,706 cases including `dirty_*`)
- **compare:** significantly slower, 0.974x [0.971 – 0.977] (half_selected 1.00x n.s., few_selected 0.95x [0.94 – 0.95]: 0.89x–0.91x from 256 to 16,384).
- **Kept:** no
- **Notes:** adding `orr` + `tst` + `b.ne` to the 18-instruction `Lloop` added 2 integer uops per block to an integer-issue-saturated loop.

## 15. Fold dirty-byte check into `tst ((w - 1) | 0xfe..fe), w`

- **Idea:** avoid an extra branch in `Lloop` by ORing `0xfefefefefefefefe` into `x6` (`w - 1`) before `tst x6, w; b.ne Ldense`, and checking for dirty bytes at `Ldense`. Also tested combining both halves into one `cbnz`.
- **check:** pass (103,706 cases)
- **compare:** significantly slower: 0.976x [0.970 – 0.982] with two `tst+b.ne`; 0.959x [0.957 – 0.961] with single `cbnz`.
- **Kept:** no
- **Notes:** still +2 integer uops per block in `Lloop` (14 vs 12); `cbnz` also lost macro-fusion of `tst + b.ne`.

## 16. Chunked NEON validation ahead of unmodified `Lloop`

- **Idea:** validate 256-byte chunks on the idle NEON pipes (`ldp q` + `orr` + `umaxv` + `fmov` + `cmp #1`) so `Lloop` stays unchanged.
- **check:** pass (103,706 cases)
- **compare:** significantly slower, 0.965x [0.962 – 0.969] (few_selected 0.93x: 0.81x–0.90x from 64 to 16,384).
- **Kept:** no
- **Notes:** reading the mask a second time in L1 plus the chunk overhead cost roughly the same 30 ns at 4,096 as +2 integer uops in `Lloop`, and hurt small sizes (64, 256).

## 17. Accept any non-zero byte directly via `bic #7` on `clz` and `rbit+clz`, unroll `Lloop` by 2, specialize `Ldense_hi`/`Ldense_lo`

- **Idea:** for any 64-bit word with at most one set bit at byte `k` bit `b` (covering every power-of-two byte 1, 2, 4, ..., 128), `clz(w) & ~7 = 56 - 8k` regardless of `b`, so `x0 - (clz(w) & ~7) + 56` is the exact element address with zero dirty-byte branches. A byte with two bits set (or two single-bit bytes) passes the `<= 2 bits` test in `Ldense`, where `clz & ~7` and `rbit + clz & ~7` hit the highest and lowest non-zero byte; 3+ bits fall through to `Lblend` (`cmtst`), which already handles any non-zero byte. Unrolled `Lloop` by 2 (`Lloop2`, `.p2align 5`) and split `Ldense` into `Ldense_hi` (first half already passed with <= 1 bit, `x10`/`x8` already updated, `x6 = x5 - 1`) and `Ldense_lo` (`x4 != 0`, `x10` already updated, `x6 = x4 - 1`).
- **check:** pass (103,706 cases)
- **compare:** significantly faster, 1.007x [1.003 – 1.011] (half_selected 1.00x [1.00 – 1.01] n.s.; few_selected 1.01x [1.01 – 1.02]: 1.01x at 1,024, 1.02x at 4,096, 1.05x at 262,144, 1.11x at 1,048,576).
- **Kept:** yes
- **Notes:** no dirty-byte branch anywhere in the kernel, and faster than the 0/1-only baseline.

## 18. Write only the selected elements in the dense path

- **Idea:** required by [issue 674](https://github.com/sofeikov/hotkernels/issues/674): the blend undid writes that another process made to unselected elements. NEON has no masked store, so a dense block of 16 now makes one 8-byte store per element, always, and only the address depends on the mask. A selected element's store goes to that element, an unselected one's to the block's highest selected element, which gets the value anyway. The 16 positions are made at once in one byte vector: `cmtst`, `and` with 1 to 16, `umaxv` for the highest, `bsl` against it. A block with nothing selected is skipped. `x` is never loaded.
- **check:** pass (103,706 cases)
- **compare:** significantly slower, 0.807x [0.801 – 0.813]. half_selected 0.66x (0.73x at 16, 0.54x at 1,024, 0.75x at 65,536, 0.72x at 1,048,576, 0.80x at 16,777,216); few_selected 0.98x.
- **Kept:** no: replaced by attempt 19 before it was merged. It did not go far enough. Below 16 elements the scalar loop of attempt 1 still loaded and stored back every element. A block's highest selected element was stored to up to 16 times, and the sparse chains of attempts 8 and 9 repeat the last selected element's store, so a write made to that element after it was filled could be undone.
- **Notes:** the cost is the number of stores, 16 for each block against 8 of the blend, at two per cycle on the Apple M1 Pro. The 1-minute load average was 78, so these figures are to be read as ratios.

## 19. Store to each selected element once: list the positions, then store

- **Idea:** required by [issue 674](https://github.com/sofeikov/hotkernels/issues/674): write nothing else, and nothing twice. 64 mask bytes are packed into 64 bits, a table of 256 rows gives the positions in each eight bits, and a second loop stores once to each position listed on the stack. Below 64 elements each element has one store, an unselected one's to a slot in the kernel's own frame. `x` is never loaded.
- **check:** pass (103,706 cases)
- **compare:** against the blend on `main`: significantly slower, 0.784x [0.779 – 0.789]. half_selected 0.75x (attempt 18: 0.66x), few_selected 0.82x (attempt 18: 0.98x).
- **Kept:** yes, with attempt 20
- **Notes:** 10 stores and 10 loads for 16 elements at half selected, where attempt 18 made 16 stores. At few selected the listing costs the same as at half and is most of the time. A copy of the kernel in which every store adds one to its element showed one store for each selected element and none for any other: every size from 0 to 700 and 16 larger ones, ten masks each.

## 20. At most eight selected of 64: take the positions from the bits, no list

- **Idea:** with few selected the table and the list do more work than the stores. Take the highest set bit eight times (`clz`, `lsr`, `bics`), always eight, and let the flags of `bics` send the store to the slot when no bit is left. A block with more goes to the list, which keeps going until fewer than one element in eight of a block is selected.
- **check:** pass (103,706 cases)
- **compare:** against the blend on `main`: significantly slower, 0.897x [0.892 – 0.902]. half_selected 0.74x (0.72x at 16, 0.59x at 64, 0.66x at 256, 0.70x at 4,096, 0.76x at 65,536, 0.79x at 1,048,576, 0.87x at 16,777,216); few_selected 1.08x (0.72x at 16, 1.37x at 64, 0.99x at 256, 1.10x at 65,536, 1.32x at 1,048,576).
- **Kept:** yes, for correctness, although the exemption for a required change asks for "not significantly slower". The maintainer decides on the pull request.
- **Notes:** what is left is half selected, where the blend made 8 stores for 16 elements and this makes 8 stores, 8 loads of positions and the listing. Eight at a time and one in eight were chosen from a rough side-by-side timing outside the judge, since no timed distribution lies between 5% and 50%: six at a time and one in twelve were level at 5% selected and up to 5% slower from 7% to 9%. The 1-minute load average was about 120 for attempts 19 and 20, so the figures are to be read as ratios.

## 21. Skip steps with nothing selected, and store whole vectors to steps selected throughout

- **Idea:** give masks that are all False, all True or made of long runs back what the blend had for them. After eight steps of 64 in a row with nothing selected, or at once when the first has nothing, a short loop looks for the next step that has something. In list mode a step with all 64 selected is stored with `stp q, q` and not listed. Each element still has one store.
- **check:** pass (103,706 cases)
- **compare:** against the blend on `main`: significantly slower, 0.889x [0.878 – 0.901]. half_selected 0.76x (0.72x at 16, 0.59x at 64, 0.66x at 256, 0.73x at 4,096, 0.76x at 65,536, 0.80x at 1,048,576); few_selected 1.04x (0.72x at 16, 1.21x at 64, 0.97x at 256, 1.03x at 4,096, 1.23x at 1,048,576).
- **Kept:** yes, although no timed distribution reaches either path, so the judge cannot say what they gain. Without them attempt 20 was slower than NumPy on a mask that selects nothing, which no installed call may be ([delivery-design.md](../../../docs/delivery-design.md), criterion 5), and slower than `main` on that mask and on a full one. They restore what the replaced kernel did and are not tuned further. The maintainer decides on the pull request.
- **Notes:** from Python, `x[mask] = 0.0` against NumPy, this kernel and then `main`: nothing selected 5.9x and 2.7x at 4,096 elements, 2.9x and 1.7x at 1,048,576; everything selected 5.6x and 4.8x, 2.9x and 2.6x; runs of 300 4.6x and 4.3x, 3.0x and 2.5x. The machine was very busy (load average above 300, and about 730 for the comparison), so all figures are to be read as ratios. Compared again at a load average of 5 to 6: 0.877x [0.871 – 0.883], half_selected 0.74x (0.72x at 16, 0.59x at 64, 0.70x at 4,096, 0.79x at 1,048,576), few_selected 1.04x (0.72x at 16, 1.20x at 64, 1.03x at 4,096, 1.28x at 1,048,576). From Python again at 4 to 5, this kernel and then `main`: nothing selected 5.8x and 2.8x, 2.9x and 1.7x; everything selected 5.7x and 4.8x, 3.1x and 2.6x; runs of 300 4.6x and 4.3x, 2.9x and 2.4x. The counting copy of attempt 19 again showed one store for each selected element and none for any other, in about 40,000 cases that include all-False and all-True masks and long runs.

## Not tried, and why

- **Wider or fewer stores in the blend.** The blend is at the core's limit of about three memory operations per cycle (attempt 6); NEON has no store wider than 16 bytes, and attempt 4 showed loop overhead is not the limit.
- **Testing blocks at a finer grain than 16 elements** (four stores per block chosen per 4 elements): about 40 instructions per block, no faster than the blend.
- **Tuning for masks of connected regions,** beyond what attempt 21 does to stay ahead of NumPy: no timed distribution holds such a mask, so `spec.py` needs that case first.

## Result before attempt 18

`uv run judge run maskfill_f64 --unlocked`, check PASS (30,482 cases): 4.61x [4.57 – 4.65] over naive C across both distributions, 17.1x [17.07 – 17.15] over NumPy. half_selected 7.35x [7.24 – 7.45] over naive C (2.90x–3.62x up to 16,384, where naive C's branches are memorised; 16.6x–20.3x from 65,536 up, where they are not). few_selected 2.90x [2.88 – 2.91] (1.60x at 16, 2.36x–2.83x from 64 to 65,536, 3.13x–4.72x from 262,144 up).
