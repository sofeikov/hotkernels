# argmin_f32 attempts (arm64)

Siblings (see [Families](../../README.md#families)): `argmax_f32` (the other direction). After a kept change, check whether it carries to each.

## 1. Scalar baseline

- **Idea:** simplest correct version: one element per step, `fcmp` for NaN and for strictly smaller.
- **check:** pass
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** starting point only; same shape as naive C.

## 2. Port of the tuned argmax_f32 design

- **Idea:** the final argmax_f32 kernel with the comparison reversed (see `kernels/argmax_f32/attempts.md` for how it was reached): `fmin`/`fminv` instead of `fmax`/`fmaxv`, `csel ... mi` (strictly less) for the best-block pointer, and the running minimum starts from `x[0]` instead of an infinity constant. Above 64 elements: 64-element blocks, 15 `fmin` and one `fminv` per block, one `fcmp` driving `b.vs` (NaN in this block), `csel` and a scalar `fmin`; at the end only the best block is rescanned. Up to 64 elements: straight-line code over a front half and an overlapping back half; two-step search through "quads" above 32. Below 8 elements: scalar.
- **check:** pass
- **compare:** significantly faster, 14.1x [14.04 – 14.13]
- **Kept:** yes
- **Notes:** timings match argmax_f32 size for size (0.027 ns per element in the first-level cache, 0.049 in the second level, about 0.07 at 16.7M). Lessons carried over from argmax_f32: `fmaxp` broadcast instead of `fmaxv` + `dup` makes no difference (its attempt 3); software prefetch hurts (5); a deeper two-step rescan after the block loop is slower because that phase is paid for by its latency (9); lane-wise block-number tracking is slower than scalar `csel` tracking (10).

## 3. Straight-line path for 128 < n <= 256 over sixteen quads

- **Idea:** same change as argmax_f32 attempt 15: build sixteen quad minima (eight from the start, eight ending at n), take the minimum, find the first quad that holds it from one 64-bit mask, then compare that quad's 16 elements, instead of four rounds of the block loop plus a rescan.
- **check:** pass
- **compare:** significantly faster, 1.003x [1.002 – 1.006], repeated: 1.005x [1.004 – 1.006]
- **Kept:** yes
- **Notes:** n = 256 goes from 13.2 to 12.7 ns (1.04x, 1.05x on the repeat); no other timed size changes. Other argmax_f32 attempts not repeated here because they failed there on code this kernel shares instruction for instruction: one integer operation fewer on the n <= 16 path (its attempt 7), pairwise reduction instead of `fminv` in the loop (11, 13), loop alignment (12), nibble masks with a `csel` tree at the end of the rescan (14).

## Final result (after attempt 3)

`uv run judge run argmin_f32 --unlocked`: check PASS (18,081 cases). Overall 22.8x [22.68 – 22.85] over naive C and 22.7x [22.62 – 22.81] over NumPy. The kernel is argmax_f32 with the comparison reversed, instruction for instruction.

| n | kernel | naive C | speedup | NumPy | speedup |
|---|---|---|---|---|---|
| 16 | 1.7 ns | 10.3 ns | 6.03x [6.00 – 6.07] | 609.0 ns | 357x [354 – 360] |
| 64 | 4.1 ns | 54.9 ns | 13.3x [13.18 – 13.36] | 668.0 ns | 162x [160 – 163] |
| 256 | 12.9 ns | 303.9 ns | 23.6x [23.50 – 23.74] | 730.9 ns | 56.8x [56.55 – 57.25] |
| 1,024 | 34.1 ns | 1.3 us | 38.9x [38.73 – 39.08] | 1.1 us | 31.5x [31.37 – 31.68] |
| 4,096 | 119.4 ns | 5.4 us | 45.6x [45.26 – 45.91] | 2.5 us | 20.5x [20.38 – 20.70] |
| 16,384 | 459.0 ns | 21.6 us | 47.1x [46.58 – 47.35] | 7.8 us | 17.1x [16.95 – 17.15] |
| 65,536 | 3.3 us | 86.9 us | 26.6x [26.44 – 26.78] | 29.6 us | 9.06x [9.00 – 9.14] |
| 262,144 | 13.0 us | 342.3 us | 26.4x [25.81 – 27.04] | 115.8 us | 8.92x [8.73 – 9.12] |
| 1,048,576 | 54.5 us | 1.37 ms | 25.1x [24.88 – 26.05] | 457.8 us | 8.40x [8.30 – 8.75] |
| 4,194,304 | 300.0 us | 5.37 ms | 17.9x [17.71 – 18.06] | 1.79 ms | 5.95x [5.89 – 6.02] |
| 16,777,216 | 1.27 ms | 21.52 ms | 17.0x [16.74 – 17.04] | 7.15 ms | 5.64x [5.57 – 5.67] |

Not measured by the judge, timed outside it (best of 7, one input): ascending, descending and all-equal inputs take the same time as random ones (about 440 ns at 16,384 in all four cases). A NaN as the first element returns in 3.5 to 10 ns at any size; a NaN as the last element costs 114 ns at 256 and 472 ns at 16,384.

## Bounding the second look ([issue 56](https://github.com/sofeikov/hotkernels/issues/56))

The attempts below are a safety change, not a speed change. Issue 56 asks for them to be kept if `judge check` passes and `judge compare` finds them not slower, rather than significantly faster. The rule in AGENTS.md is the maintainer's to relax; the pull request that brings them says so. Timed on the Apple M1 Pro with other work on the machine (load average 3 to 6).

## 4. A branch to the scalar loop when the second look finds nothing

- **Idea:** the kernel reads the array twice, and the second look trusted the first. Stop the NaN scan at the end of the array (`cmp` + `b.hs` per element, on the NaN path only), and test each mask of the second look for zero (`cbz`); either case can only happen if another thread wrote to the array during the call, and sends the call to the scalar loop, which answers from one pass and stays inside the array.
- **check:** pass
- **compare:** significantly slower, 0.988x [0.987 – 0.989]
- **Kept:** no
- **Notes:** the cost is at the same sizes as argmax_f32: a `cbz` on the mask the result is computed from. The race probe, a C program outside the judge (two threads: one calls the kernel 200,000 to 1,000,000 times per size at 19 sizes from 5 to 4,096 elements, the other rewrites one element, the last or the middle one, between NaN and the background value, or between the extreme and the background value; the array ends at an inaccessible page), gave a `SIGBUS` on the kernel before this change in every NaN case; writing the extreme gave no index out of range in 3.8 million calls, though the code had the same hole, and nothing out of range after it.

## 5. Bound the masks without a branch: `orr #1` after `rbit`

- **Idea:** keep the bounded NaN scan of the previous attempt, and replace each `cbz` on a mask by `orr x10, x10, #1` between `rbit` and `clz`. A mask with a bit set gives the same lowest bit as before; an empty one, which only a concurrent writer can produce, gives the last element the mask covers, which is inside the array. One integer operation on the chain that computes the result, and no branch.
- **check:** pass
- **compare:** significantly slower, 0.997x [0.995 – 0.998]
- **Kept:** yes, as the safety change issue 56 asks for (see above)
- **Notes:** 64, 256 and 1,024 elements 0.99x each: one cycle on the path that returns the result. From 4,096 elements up, level. The race probe of attempt 4 finds no index out of range and no fault, with a million calls per size and per kind of write. The x86-64 kernels already bounded both looks.
