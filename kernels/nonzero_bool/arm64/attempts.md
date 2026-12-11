# nonzero_bool attempts (arm64)

Siblings (see [Families](../../README.md#families)): `nonzero_from_bool` (the same with a start index). After a kept change, check whether it carries to each.

All judge commands in this run were passed `--unlocked`, because the spec is not on `main` yet. Other agents were timing kernels on the same machine, so intervals are wider than usual.

## 1. Scalar baseline

- **Idea:** the naive loop in assembly: store every index at `out[k]`, advance `k` by the mask byte.
- **check:** pass
- **compare:** not run (first version, nothing to compare against)
- **Kept:** yes
- **Notes:** starting point only; expected to match naive C.

## 2. Eight mask bytes per step with a 256-entry position table

- **Idea:** load 8 mask bytes as a u64; one multiply packs them into an 8-bit mask, another gives 8x the true count. The mask indexes a 2 KB table whose 8-byte entry lists the positions of the true bytes in order. Widen those to 64 bits (`ushll` x3), add the block's base index (`uaddw`/`uaddw2` x4) and store all 64 bytes at the write pointer (`stp q` x2). Write pointer advances once per 8 elements. Scalar tail.
- **check:** pass
- **compare:** significantly faster, 2.55x [2.55 – 2.56]
- **Kept:** yes
- **Notes:** half_selected 2.37x, few_selected 2.75x. About 0.119 ns per element in L1 (roughly 3 cycles per 8). half_selected falls to 1.5 to 2.2x above 1M elements, where the output stream is memory-bound.

## 3. Sparse path: 64 mask bytes to a bitmask, 8 unconditional extractions

- **Idea:** per 64 mask bytes, build a 64-bit bitmask in NEON (`ushl` by 0..7, three rounds of `addp`, `fmov`) and count it (`cnt`, `addv`). If at most 8 bytes are true, extract 8 positions with `rbit`/`clz`/`x & (x-1)`, no branches, and store all 8 (extras are rubbish in the scratch buffer). Otherwise run the dense table code (attempt 2) for those 64 bytes. After a dense stretch, go back to sparse if at most 1 in 8 bytes was true, else run a longer dense stretch (up to 512 bytes) before looking again. About 70 instructions per 64 bytes in the sparse path against about 170 dense.
- **check:** pass
- **compare:** significantly faster, 1.24x [1.24 – 1.24]
- **Kept:** yes
- **Notes:** few_selected 1.65x (1.9x from n=1,024 up). half_selected 0.93x: unchanged from n=1,024 to 1M, but n=16 is 0.67x (3.0 to 4.5 ns), n=64 0.85x, n=256 0.94x, from the extra setup and the failed sparse attempt on the first block. 16M half_selected read 0.88x in this run; other agents were timing at the same time and that size is memory-bound, so it needs a recheck. Next: cut the small-n overhead.

## 4. Separate loop for n < 64 and for the leftover after the main loops

- **Idea:** inputs under 64 bytes go straight to the plain 8-byte dense loop from attempt 2 (no bitmask constants, no stretch bookkeeping); the same loop finishes what is left after the sparse/dense main loops.
- **check:** pass
- **compare:** significantly faster, 1.03x [1.03 – 1.03]
- **Kept:** yes
- **Notes:** n=16 goes from 4.5 to 3.3 ns (1.40x); everything else within 1 to 2%. 16M half_selected read 0.96x, again while other agents were running.

## 5. Cheaper sparse extraction, two tiers of 6 and 12

- **Idea:** three changes to the sparse path, tried together after timing-only experiments showed it is limited by instruction count (about 6 per cycle), not by the dependency chain: (a) reverse the bitmask once (`rbit`) and extract with `clz` / `lsr` / `bic` instead of `rbit` + `clz` + `sub` + `and` per position; (b) extract only 6 positions when the count is at most 6, a second copy extracts 12 when it is 7 to 12, and the dense code takes more than 12; (c) loop on the mask pointer against an end pointer instead of keeping a separate remaining count.
- **check:** pass
- **compare:** significantly faster, 1.17x [1.16 – 1.17]
- **Kept:** yes
- **Notes:** few_selected 1.39x, half_selected 0.98x (4M and 16M read 0.90x and 0.92x; the dense loop itself is unchanged, see the next entry for a noise check). Local timing of the tier sizes at 5% density: 4/8 was fastest up to 262,144 elements but slowest at 4M (0.072 ns per element against 0.046 for 6/12). The benchmark repeats one input, so the predictor memorises which blocks take the second tier; 4M is too long to memorise. 6/12 was chosen as the best on unmemorised data, not the best on the benchmark.

## 6. Dense: 32-bit position table and a count table (local timing only)

- **Idea:** replace the 8-byte table entry plus three `ushll` with a 32-byte entry of 32-bit positions (two `ldr q`, 8 KB table, index from `lsr #55` of a reversed-bit multiply), and replace the count multiply with a 16-bit count table load. Three instructions fewer per 8 bytes.
- **check:** not run through the judge
- **compare:** not run; local microbenchmark, half density, ns per element: 0.115 before, 0.140 with both tables, 0.123 with the position table only (n=16,384); 0.120 / 0.135 / 0.119 at n=1,024.
- **Kept:** no
- **Notes:** each extra register-offset table load costs more than the two or three NEON instructions it replaces. Timing-only deletions showed about 0.14 cycles per NEON instruction and about 0.22 per store micro-op in this loop.

## 7. Dense stretch loop: 16 mask bytes per iteration

- **Idea:** two 8-byte blocks per iteration in the dense stretch loop (`ldp` for the mask words, two base-index vectors, one loop branch per 16 bytes). The small-n loop keeps 8 per iteration.
- **check:** pass
- **compare:** significantly faster, 1.016x [1.015 – 1.017]
- **Kept:** yes
- **Notes:** half_selected 1.03x (3 to 5% from n=64 to 4M; 16M read 0.97x), few_selected 1.00x.

## 8. `dc zva` on the output line ahead of the write pointer (local timing only)

- **Idea:** half_selected above 1M elements is limited by memory traffic, and part of it is reading output cache lines only to overwrite them. Zero the 64-byte line 64 bytes past the write pointer before each block's stores, so the line does not have to be fetched (the scratch output allows writing there).
- **check:** not run through the judge
- **compare:** not run; local microbenchmark, half density: 0.129 to 0.254 ns per element at n=4M, 0.110 to 0.244 at n=16,384.
- **Kept:** no
- **Notes:** twice as slow at every size, including the memory-bound ones. The timing variant did not bound the zeroing at the end of the buffer and was never a candidate as written.

## 9. Densities between the two benchmark distributions (local measurement only)

- **Idea:** check the sparse/dense choice on masks the predictor has not seen (1,024 different masks of 4,096 bytes), at densities the judge does not time.
- **check:** not run through the judge
- **compare:** not run; ns per element at 2% / 5% / 10% / 20% / 50%: 0.038 / 0.045 / 0.127 / 0.110 / 0.112, against 0.116 at every density for the dense-only version (attempt 2).
- **Kept:** nothing changed
- **Notes:** known weakness, not visible to the judge: at 10% density the count sits on the boundary between the two sparse tiers, the tier branch is mispredicted about half the time, and this kernel is 9% slower than dense-only. See compress_f32 attempt 14.

## Final result (`uv run judge run nonzero_bool --unlocked`, after attempt 9)

- **check:** pass (7,268 cases)
- **vs naive C:** 4.27x [4.26 – 4.28] overall; half_selected 2.67x [2.66 – 2.68], few_selected 6.83x [6.81 – 6.84]
- **vs NumPy:** 15.7x [15.60 – 15.68] overall; half_selected 10.7x [10.67 – 10.75], few_selected 22.9x [22.73 – 22.93]
- **Smallest per-size speedups vs naive C:** n=16 2.20x in both distributions; half_selected 16M 2.45x.
- **Stopped because:** no untried idea left that is expected to help; see attempt 9 for the known weakness at about 10% density.


## Domain widening (issue 273): decline on mask bytes above 1

- **Idea:** Check loaded mask words for bytes above 1 (`tst ..., #0xfefefefefefefefe; b.ne Ldecline` returning `-1`) in `Ldense_loop` and `Lsmall`, with `cmp + cset` in `Ltail_loop`. In `Lsparse`, accumulate raw mask bytes with off-critical-path `orr` into `v22` (checked once at `Lrest` via `fmov + mov + orr + tst`), defer dense setup (`Lpositions`, `x10`, `x11`, `v18`) off the sparse entry path, add a 16-byte path in `Lsmall`, and widen `Lpositions` to 16-bit entries (`ldr q`) to drop two `ushll .8h` per 16 bytes.
- **check:** pass, 11,003 cases (including `dirty_*`).
- **compare:** no significant difference, 0.983x [0.964 – 1.003] (`half_selected` 0.97x, `few_selected` 1.00x). Earlier `umin` in `Lsparse` was 0.964x; a `rbit + sub + and` bit-extraction attempt was 0.934x (extra `rbit` port pressure on Apple Silicon) and was reverted.
- **Kept:** yes (domain requirement; removes `hk_mask_is_clean` and TOCTTOU race).
