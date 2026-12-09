# argmin_f64 attempts (arm64)

Siblings (see [Families](../../README.md#families)): `argmax_f64` (the other direction). After a kept change, check whether it carries to each.

## 1. Scalar baseline

- **Idea:** simplest correct version: one element per step, `fcmp` for NaN and for strictly smaller.
- **check:** pass
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** starting point only; same shape as naive C.

## 2. Port of the tuned argmax design

- **Idea:** the argmax_f64 kernel with the comparison reversed (see `kernels/argmax_f32/attempts.md` for how the design was reached and `kernels/argmax_f64/attempts.md` for the two-lane port): `fmin`/`fminp` instead of `fmax`/`fmaxp`, and `csel ... mi` (strictly less) for the best-block pointer. Above 64 elements: 32-element blocks, 15 `fmin` and one scalar `fminp` per block, one `fcmp` driving `b.vs` (NaN in this block), `csel` and a scalar `fmin`; at the end only the best block is rescanned. Up to 64 elements: straight-line code over a front half and an overlapping back half; two-step search through 8-element "quads" above 16. Below 4 elements: scalar.
- **check:** pass
- **compare:** significantly faster, 7.43x [7.38 – 7.47]
- **Kept:** yes
- **Notes:** timings match argmax_f64 size for size. Lessons carried over from argmax_f32: software prefetch hurts (its attempt 5); a deeper two-step rescan after the block loop is slower because that phase is paid for by its latency (9); lane-wise block-number tracking is slower than scalar `csel` tracking (10).

## 3. Two-step search for 8 < n <= 16

- **Idea:** same change as argmax_f64 attempt 3: compare the four pair minima the tree already produces, then reload and compare only the two vectors of the first pair that holds the minimum (22 vector operations instead of 25).
- **check:** pass
- **compare:** significantly faster in three of five runs: 1.005x [1.004 – 1.005], 1.006x [1.004 – 1.007], 1.006x [1.001 – 1.009]. The other two were not significant, with wide intervals from noise at the large sizes: 1.004x [1.000 – 1.012] and 0.992x [0.978 – 1.029].
- **Kept:** yes
- **Notes:** n = 16 was 1.06x in all five runs (2.6 -> 2.4 ns) and no other size is touched by the change. The overall gain is small enough that noise at 4M and 16M can hide it; kept because the per-size effect is stable and the same change passed twice out of twice on argmax_f64.

## Final result (after attempt 3)

`uv run judge run argmin_f64 --unlocked`: check PASS (18,081 cases). Overall 12.2x [12.10 – 12.23] over naive C and 16.8x [16.74 – 16.92] over NumPy. The kernel is argmax_f64 with the comparison reversed, instruction for instruction.

| n | kernel | naive C | speedup | NumPy | speedup |
|---|---|---|---|---|---|
| 16 | 2.5 ns | 10.2 ns | 4.15x [4.11 – 4.19] | 600.4 ns | 245x [242 – 247] |
| 64 | 6.3 ns | 53.2 ns | 8.42x [8.41 – 8.48] | 651.5 ns | 103x [103 – 104] |
| 256 | 19.1 ns | 296.1 ns | 15.5x [15.44 – 15.80] | 784.8 ns | 41.1x [40.88 – 41.55] |
| 1,024 | 61.9 ns | 1.3 us | 21.3x [21.17 – 21.50] | 1.3 us | 21.8x [21.63 – 22.03] |
| 4,096 | 238.3 ns | 5.4 us | 22.7x [22.59 – 22.86] | 3.5 us | 14.9x [14.85 – 14.99] |
| 16,384 | 950.4 ns | 21.9 us | 23.0x [22.67 – 23.27] | 12.8 us | 13.5x [13.26 – 13.58] |
| 65,536 | 6.5 us | 86.6 us | 13.3x [13.05 – 13.46] | 47.8 us | 7.33x [7.20 – 7.43] |
| 262,144 | 26.0 us | 344.7 us | 13.3x [13.15 – 13.39] | 187.8 us | 7.23x [7.14 – 7.30] |
| 1,048,576 | 119.2 us | 1.38 ms | 11.6x [11.43 – 11.70] | 745.9 us | 6.26x [6.20 – 6.34] |
| 4,194,304 | 682.9 us | 5.50 ms | 8.06x [7.68 – 8.37] | 2.99 ms | 4.38x [4.17 – 4.53] |
| 16,777,216 | 2.48 ms | 21.63 ms | 8.72x [8.52 – 8.87] | 11.65 ms | 4.69x [4.58 – 4.79] |

Not measured by the judge, timed outside it (best of 7, one input): ascending, descending and all-equal inputs take the same time as random ones (about 890 to 920 ns at 16,384). A NaN as the first element returns in about 3 ns at any size; a NaN as the last element costs 25 ns at 256 and 907 ns at 16,384.

## Bounding the second look ([issue 56](https://github.com/sofeikov/hotkernels/issues/56))

The attempts below are a safety change, not a speed change. Issue 56 asks for them to be kept if `judge check` passes and `judge compare` finds them not slower, rather than significantly faster. The rule in AGENTS.md is the maintainer's to relax; the pull request that brings them says so. Timed on the Apple M1 Pro with other work on the machine (load average 3 to 6).

## 4. A branch to the scalar loop when the second look finds nothing

- **Idea:** the kernel reads the array twice, and the second look trusted the first. Stop the NaN scan at the end of the array (`cmp` + `b.hs` per element, on the NaN path only), and test each mask of the second look for zero (`cbz`); either case can only happen if another thread wrote to the array during the call, and sends the call to the scalar loop, which answers from one pass and stays inside the array.
- **check:** pass
- **compare:** significantly slower, 0.994x [0.993 – 0.995]
- **Kept:** no
- **Notes:** the cost is at the paths of 16 to 1,024 elements: a `cbz` on the mask the result is computed from. The race probe, a C program outside the judge (two threads: one calls the kernel 200,000 to 1,000,000 times per size at 19 sizes from 5 to 4,096 elements, the other rewrites one element, the last or the middle one, between NaN and the background value, or between the extreme and the background value; the array ends at an inaccessible page), gave a `SIGBUS` on the kernel before this change in every NaN case; writing the extreme gave no index out of range in 3.8 million calls, though the code had the same hole, and nothing out of range after it.

## 5. Bound the masks without a branch: `orr #1` after `rbit`

- **Idea:** keep the bounded NaN scan of the previous attempt, and replace each `cbz` on a mask by `orr x10, x10, #1` between `rbit` and `clz`. A mask with a bit set gives the same lowest bit as before; an empty one, which only a concurrent writer can produce, gives the last element the mask covers, which is inside the array. One integer operation on the chain that computes the result, and no branch.
- **check:** pass
- **compare:** significantly slower, 0.995x [0.995 – 0.996]
- **Kept:** yes, as the safety change issue 56 asks for (see above)
- **Notes:** 16 elements 0.96x (2.5 against 2.4 ns), 64 elements 0.99x: one cycle on the path that returns the result. From 4,096 elements up, level. The race probe of attempt 4 finds no index out of range and no fault, with a million calls per size and per kind of write. The x86-64 kernels already bounded both looks.
