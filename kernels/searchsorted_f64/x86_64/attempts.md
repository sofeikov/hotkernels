# searchsorted_f64 attempts (x86_64)

All runs on an Intel Core i5-14600KF (Raptor Lake, performance core, 48 KB first-level and 2 MB second-level cache per core, 24 MB third-level cache shared), Linux, locked, pinned to one performance core by the judge.

What the compiler does with `naive.c` (`clang -O3 -march=native`): one search at a time with a branch per step. The judge times the same needles again and again, so with 64 needles the branches are learnt and the naive C takes 6 to 17 ns per needle up to 262,144 elements; with 1,000 needles they are not, and it takes 34 ns per needle at 1,024 elements and 120 ns at 1,048,576. NumPy takes 78 ns per needle at 1,048,576 with 1,000 needles.

## 1. Baseline: sixteen branch-free searches in step, probes by `vgatherqpd`

- **Idea:** the design's candidate. One search is a fixed number of steps that depends only on n: `half = (len + 1) / 2; if a[lo + half - 1] < needle: lo += half; len -= half`. The answer is always in `lo .. lo + len` and `lo + len` never grows, so every probe is inside `a` whatever the data, sorted or not. Sixteen searches in four registers: per register one `vgatherqpd`, one `vcmpltpd` against the needles, one `vpand` with `half` and one `vpaddq`. A NaN in `a` compares false, which is right for every needle that is not a NaN. **A NaN needle** compares false at every step and gets 0; the needles are tested for NaN as they are read (one `vcmpunordpd` per two registers), and only if one was seen is its answer found, by one more search of `a` for its first NaN, and written over the answers of the NaN needles. One to three needles are searched one at a time in general registers with `cmova`; four to fifteen take one register at a time; a leftover is covered by a last group that overlaps the one before it.
- **check:** pass
- **compare:** not run (first version). `run`: 2.77x over naive C overall (64 needles 1.74x, 1,000 needles 4.40x), 3.82x over NumPy.
- **Kept:** yes
- **Notes:** slower than the instruction count allows: with 1,000 needles and 1,024 elements, 0.38 ns per needle and step, which is 32 cycles for a step of sixteen searches. A gather can start every two to three cycles on this processor (measured: 2.2), but the chain from one step of a search to its next (gather, compare, add) is about thirty cycles long, so four gathers in flight leave most of the time idle. At 4,194,304 and 16,777,216 with 64 needles the kernel was slower than the naive C (0.91x and 0.87x).

## 2. Up to 64 searches in step, their positions kept in `out`

- **Idea:** sixteen gathers in flight in place of four. Sixteen registers cannot hold sixteen vectors of positions and their needles, so the positions live in `out`, which is exactly one 64-bit slot per needle, and the needles stay in `v` as the compare's memory operand. A step loads a vector of positions, gathers, compares, adds and stores it back, for each vector of the chunk in turn. The first step needs no gather: every search probes the same element, which is broadcast. A count that is not a multiple of four is finished by one more vector in registers that ends with the last needle.
- **check:** pass
- **compare:** significantly faster, 1.917x [1.902 – 1.932]
- **Kept:** yes
- **Notes:** 2.0x to 2.4x up to 262,144 elements for both needle counts; 1.35x to 1.4x at 4,194,304 and 16,777,216. With 1,000 needles and 1,024 elements a step now costs 0.9 cycles per needle. The gather writes into its destination under a mask, which makes the destination an input: it is zeroed before each gather so that no probe waits for the one before.

## 3. More searches in step when `a` does not fit the second-level cache

- **Idea:** when the probes miss the caches, the number in flight is the number of searches in step. The chunk becomes 512 needles from 262,144 elements (2 MB).
- **check:** pass
- **compare:** significantly faster, 1.064x [1.061 – 1.068]
- **Kept:** yes
- **Notes:** only calls with more than 64 needles can change. With 1,000: 1.83x at 1,048,576, 1.52x at 4,194,304, 1.44x at 16,777,216, nothing below. Tried first as one chunk size for every n: 256 needles gave 1.72x, 1.50x and 1.31x at those three sizes and 0.97x at 262,144; 1,024 gave 1.89x, 1.43x and 1.55x, and 0.92x and 0.89x at 16,384 and 65,536, where the positions of a thousand searches are walked for every step. Both were 1.12x on the 1,000-needle table. So 64 below the threshold and 512 above it.

## Where it stood after attempt 3

The state before the work on few needles (attempts 4 to 8), kept as it was written; the section at the end of this log replaces it.

Final `judge run`:

`random`:

| n | kernel | naive C | speedup [95%] | NumPy | speedup [95%] |
|---|---|---|---|---|---|
| 16 | 51.7 ns | 531.7 ns | 10.3x [10.2 – 10.4] | 1.2 us | 23.8x [23.7 – 23.9] |
| 64 | 74.1 ns | 1.2 us | 15.6x [15.5 – 15.6] | 1.8 us | 24.5x [24.4 – 24.6] |
| 256 | 98.2 ns | 348.2 ns | 3.54x [3.54 – 3.55] | 1.3 us | 13.5x [13.4 – 13.7] |
| 1,024 | 113.4 ns | 409.8 ns | 3.61x [3.61 – 3.62] | 1.0 us | 9.05x [9.03 – 9.05] |
| 4,096 | 135.7 ns | 499.8 ns | 3.68x [3.68 – 3.69] | 1.1 us | 7.95x [7.94 – 7.96] |
| 16,384 | 185.3 ns | 655.5 ns | 3.54x [3.54 – 3.54] | 1.2 us | 6.52x [6.51 – 6.53] |
| 65,536 | 253.2 ns | 827.2 ns | 3.27x [3.27 – 3.27] | 1.3 us | 5.33x [5.32 – 5.33] |
| 262,144 | 324.2 ns | 1.1 us | 3.34x [3.34 – 3.35] | 1.5 us | 4.48x [4.47 – 4.48] |
| 1,048,576 | 584.7 ns | 1.2 us | 2.03x [2.02 – 2.03] | 1.8 us | 3.01x [2.99 – 3.01] |
| 4,194,304 | 1.5 us | 1.9 us | 1.30x [1.30 – 1.31] | 2.6 us | 1.73x [1.73 – 1.73] |
| 16,777,216 | 2.8 us | 3.7 us | 1.32x [1.29 – 1.35] | 4.2 us | 1.49x [1.46 – 1.53] |
| overall |  |  | 3.52x [3.51 – 3.52] |  | 6.36x [6.35 – 6.37] |

`random, scalars=many`:

| n | kernel | naive C | speedup [95%] | NumPy | speedup [95%] |
|---|---|---|---|---|---|
| 16 | 791.7 ns | 6.1 us | 7.67x [7.53 – 7.84] | 9.9 us | 12.5x [12.4 – 12.5] |
| 64 | 1.2 us | 16.0 us | 13.9x [13.8 – 14.6] | 19.3 us | 16.7x [16.6 – 16.9] |
| 256 | 1.5 us | 24.8 us | 16.5x [16.4 – 17.3] | 27.7 us | 18.5x [18.4 – 18.6] |
| 1,024 | 1.9 us | 33.8 us | 17.7x [17.5 – 18.5] | 36.7 us | 19.2x [19.0 – 19.3] |
| 4,096 | 2.1 us | 10.4 us | 4.93x [4.88 – 4.99] | 32.1 us | 15.2x [15.1 – 15.2] |
| 16,384 | 3.3 us | 24.4 us | 7.32x [6.98 – 7.52] | 44.9 us | 13.5x [13.4 – 13.5] |
| 65,536 | 4.6 us | 48.1 us | 10.4x [10.3 – 10.5] | 55.4 us | 12.0x [11.9 – 12.0] |
| 262,144 | 7.5 us | 62.6 us | 8.38x [8.28 – 8.53] | 66.6 us | 8.91x [8.88 – 8.97] |
| 1,048,576 | 12.6 us | 120.1 us | 9.57x [9.51 – 9.60] | 78.5 us | 6.25x [6.23 – 6.29] |
| 4,194,304 | 30.2 us | 228.8 us | 7.57x [7.47 – 7.66] | 100.2 us | 3.31x [3.29 – 3.34] |
| 16,777,216 | 55.0 us | 431.5 us | 7.85x [7.77 – 7.91] | 142.1 us | 2.58x [2.55 – 2.61] |
| overall |  |  | 9.48x [9.43 – 9.55] |  | 9.87x [9.85 – 9.89] |

All distributions: 5.77x [5.76 – 5.80] over naive C, 7.92x [7.91 – 7.93] over NumPy

With the output buffer 16 bytes behind its input (64 needles; "apart" is the same kernel with the output clear of the input):

`random`:

| n | kernel | apart | speedup [95%] | naive C | speedup [95%] |
|---|---|---|---|---|---|
| 4,096 | 134.0 ns | 133.9 ns | 1.00x [1.00 – 1.00] | 499.7 ns | 3.73x [3.73 – 3.73] |
| 16,384 | 183.9 ns | 184.9 ns | 1.01x [1.00 – 1.01] | 654.8 ns | 3.56x [3.56 – 3.56] |
| 65,536 | 251.9 ns | 249.1 ns | 0.99x [0.99 – 0.99] | 827.3 ns | 3.28x [3.28 – 3.28] |
| 262,144 | 325.6 ns | 324.8 ns | 1.00x [1.00 – 1.00] | 1.1 us | 3.33x [3.33 – 3.33] |
| 1,048,576 | 456.2 ns | 678.0 ns | 1.49x [1.48 – 1.49] | 1.2 us | 2.66x [2.66 – 2.66] |
| 4,194,304 | 1.4 us | 1.7 us | 1.15x [1.14 – 1.15] | 2.0 us | 1.36x [1.35 – 1.36] |
| 16,777,216 | 2.8 us | 2.8 us | 1.00x [0.99 – 1.00] | 3.4 us | 1.23x [1.22 – 1.24] |
| overall |  |  | 1.08x [1.08 – 1.08] |  | 2.52x [2.52 – 2.52] |

No stall; the output here sits behind the needles, which are read as often as it is written.

What holds it:

- **In the caches:** about 0.9 cycles per needle and step: a gather every two to three cycles, and about ten more instructions per four searches for the load, the mask, the compare, the add, the store and the loop.
- **Beyond the second-level cache:** the misses. With 1,000 needles a search costs 12.6 ns at 1,048,576 elements and 55 ns at 16,777,216, against 4.6 ns at 65,536.
- **64 needles against a large array:** 1.3x to 2.0x over the naive C from 1,048,576 up. The judge repeats the same 64 needles, so the naive C's branches are learnt and its probes are in the cache; a caller's needles are new each time.

The candidates the design lists for this family (`docs/x86-64-design.md`):

| Candidate | Outcome |
|---|---|
| `vgatherqpd` loads four probes in one instruction, the compare and the move of the base stay in vectors | Kept (attempts 1 and 2) |
| Scalar loads with `cmov`, sixteen or more searches interleaved | Kept only for one to three needles. Not tried for more: a search step is about six instructions in scalar form with its position in memory, against about four per search with a gather, and the scalar form was not expected to win. Not measured |
| NumPy's fused or unfused multiply-add | `interp_f64` only; see that log |
| Gathers are slow on older AMD processors and on Intel processors with the gather mitigation | Used, in every path from four needles up. Untested elsewhere |
| Masked loads and stores for leftover elements | Not needed: a leftover is one more vector that overlaps the one before |
| Non-temporal stores; alignment of data | Not tried: the output is as small as the needles, and the probes are single elements |
| An output just behind the input | No cost in the judge's close table |
| Alignment of code | The probe loop starts on a 32-byte boundary. Not varied |

**What differs from the ARM64 kernel for a caller.**

- **Fewer than a group's worth of needles** (issue 39, issue 65): there is no padded group here. One to three needles are searched one at a time; four and more go through the same code as a thousand. The judge still times no call with fewer than 64 needles.
- **Unsorted input:** the result is meaningless, as on ARM64, and the kernel stays inside its buffers by construction: `lo + len <= n` holds at every step for any data.
- **`out` is used as working storage** during the call: an element holds the search's current position until its last step.

Left untried: the first two or three steps without a gather (their probes are one of two, then four, known elements); the probe loop unrolled; a prefetch of both possible next probes.

Found here and worth trying on ARM64: nothing that carries over; the ARM64 kernel already chooses its group width by the size of `a`.

## Few needles: the timed 15-needle set

Issue 431 made the spec time 15 needles (`k15`). Before these attempts that call went through the general path: one chunk of three vectors whose positions live in `out`, then the last four needles again as one vector in registers, each searched to the end in turn. The `k15` table of `judge run` on the kernel as it stood after attempt 3 (locked, `main` at d888bcd):

| n | kernel | naive C | speedup [95%] | NumPy | speedup [95%] |
|---|---|---|---|---|---|
| 16 | 30.0 ns | 47.4 ns | 1.58x [1.58 – 1.59] | 572.1 ns | 19.1x [19.09 – 19.11] |
| 64 | 53.9 ns | 63.6 ns | 1.18x [1.18 – 1.18] | 598.7 ns | 11.1x [11.10 – 11.11] |
| 256 | 68.1 ns | 77.1 ns | 1.13x [1.13 – 1.13] | 616.9 ns | 9.06x [9.05 – 9.07] |
| 1,024 | 87.4 ns | 95.1 ns | 1.09x [1.09 – 1.09] | 629.1 ns | 7.20x [7.19 – 7.20] |
| 4,096 | 116.6 ns | 115.2 ns | 0.99x [0.99 – 0.99] | 638.9 ns | 5.48x [5.48 – 5.48] |
| 16,384 | 153.0 ns | 144.6 ns | 0.94x [0.94 – 0.95] | 688.4 ns | 4.50x [4.50 – 4.50] |
| 65,536 | 196.0 ns | 184.0 ns | 0.94x [0.94 – 0.94] | 698.4 ns | 3.56x [3.56 – 3.56] |
| 262,144 | 360.3 ns | 231.2 ns | 0.64x [0.64 – 0.64] | 741.5 ns | 2.06x [2.06 – 2.06] |
| 1,048,576 | 326.1 ns | 260.7 ns | 0.80x [0.80 – 0.80] | 772.4 ns | 2.37x [2.37 – 2.37] |
| 4,194,304 | 426.1 ns | 315.7 ns | 0.74x [0.74 – 0.74] | 832.4 ns | 1.95x [1.95 – 1.95] |
| 16,777,216 | 544.3 ns | 383.0 ns | 0.70x [0.70 – 0.71] | 895.1 ns | 1.64x [1.64 – 1.65] |
| overall | | | 0.95x [0.94 – 0.95] | | 4.59x [4.59 – 4.59] |

The kernel lost to the naive C from 4,096 elements up. The judge's timing pool holds one input from that size (`_pool_size` in `judge/bench.py`), so the same 15 needles are searched every call, the naive C's branches are learnt, and a predicted branch lets its next probe load start before the compare is done: its step is bound by throughput. A branch-free step waits for its probe, about 26 cycles with a gather (gather, compare, mask, add), and the old path paid that chain twice, once for the chunk of twelve and once for the last four, and a further store and load per step for the twelve.

## 4. Four to sixteen needles: four vectors in registers, searched together

- **Idea:** one pass in place of two. Vector i holds the needles from `min(4i, needles - 4)`, so the four vectors cover any count from 4 to 16, and a count below 16 repeats some needles, whose answers are stored twice with the same value. Positions stay in registers (no store and load per step), the four gathers of a step are independent, and the chain is paid once. The first step is a broadcast, as in the chunked path. NaN needles go to `.Lfixnan` as before.
- **check:** pass, 199,918 cases
- **compare:** significantly faster, 1.190x [1.187 – 1.193]. The judge warned of a load average of 4.0: the one-minute figure was still falling from a job that had ended a minute before, and the processor was 94% idle at the start. `k15` 1.69x [1.68 – 1.70], from 1.48x at 1,048,576 to 1.85x at 16; the default and `many` sets 1.00x.

  | n | old | new | speedup |
  |---|---|---|---|
  | 16 | 30.5 ns | 16.4 ns | 1.85x |
  | 1,024 | 87.5 ns | 52.3 ns | 1.67x |
  | 65,536 | 194.9 ns | 116.3 ns | 1.68x |
  | 262,144 | 247.5 ns | 146.0 ns | 1.69x |
  | 1,048,576 | 329.3 ns | 220.6 ns | 1.48x |
  | 16,777,216 | 545.7 ns | 349.7 ns | 1.56x |

- **Kept:** yes
- **Notes:** at 1,024 elements, 52.3 ns is 11 steps of about 28 cycles, the gather chain. With the repeated needles the naive C is still faster from 262,144 up (231 ns there).

## 5. Eight searches in step in general registers, twice for more than eight

- **Idea:** a branch-free step in general registers is `vucomisd` of the needle with the probe in memory and a `cmov` of the position, a chain of about nine cycles against about 26 for a gather. Four to sixteen needles as two passes of eight interleaved searches (the first pass needles `min(j, needles - 1)`, the second the last eight), positions kept as addresses of `a[lo]` in eight general registers (`rbx`, `rbp`, `r12` to `r14` saved below the stack pointer).
- **check:** pass, 196,586 cases
- **compare:** significantly slower, 0.887x [0.883 – 0.890]; `k15` 0.70x, from 0.41x at 16 elements to 0.86x at 1,048,576.
- **Kept:** no
- **Notes:** measured outside the judge (a loop of calls on the same needles, pinned): eight searches take about 20 cycles a step, not nine, and the same with the half kept in bytes so that neither the address nor the `lea` is scaled. A loop of independent `vucomisd` from memory, each followed by a `cmova`, runs one pair per 1.8 cycles on this processor (`vucomisd` alone, one per cycle): the scalar compare has one port and its flags have to reach the `cmov`. Eight scalar searches therefore cost about 15 cycles of throughput a step, where one gather does four searches every 2.2. The calls the judge times are independent, and the processor overlaps one with the next, so throughput counts as well as the chain.

## 6. The first three steps of four to sixteen searches without a gather

- **Idea:** the probes of the first three steps are seven known elements: `a[h1-1]`; then `a[h2-1]` or `a[h1+h2-1]` as the first step went; then one of `a[h3-1]`, `a[h2+h3-1]`, `a[h1+h3-1]`, `a[h1+h2+h3-1]` as the first two went. Every needle is compared with all seven at once, and `vblendvpd` picks the compares the search would have made (`m2 = m1 ? f : e`, `m3` from two levels), so the answer is the sequential search's for any data, sorted or not; then `lo = (m1 & h1) + (m2 & h2) + (m3 & h3)`. Two gather steps, about 26 cycles each, become compares that wait for nothing and three blends. Taken from n = 4, the first size with three steps; the seven broadcasts take seven registers, so the halves are kept as vectors below the stack pointer and the needles are read from `v` as memory operands.
- **check:** pass, 199,253 cases
- **compare:** significantly faster, 1.032x [1.029 – 1.035]; `k15` 1.10x [1.10 – 1.10], from 1.06x at 4,096 elements to 1.17x at 64; the default and `many` sets 1.00x. (The judge reported a load average of 2.9: the processor was 94% idle, the figure carried the judge's own checks.)

  | n | old | new | speedup |
  |---|---|---|---|
  | 16 | 16.6 ns | 15.5 ns | 1.08x |
  | 64 | 29.9 ns | 25.8 ns | 1.17x |
  | 1,024 | 52.3 ns | 48.9 ns | 1.07x |
  | 65,536 | 116.4 ns | 105.2 ns | 1.11x |
  | 1,048,576 | 221.2 ns | 191.6 ns | 1.15x |
  | 16,777,216 | 348.7 ns | 319.8 ns | 1.07x |

- **Kept:** yes
- **Notes:** about 3.5 ns a call saved, as expected for two gather steps; less than the 58 cycles of chain that were taken out, because consecutive calls overlap.

## 7. No zeroing of the gathers' destinations in the register loop

- **Idea:** a gather merges into its destination, which makes the destination an input; the four `vpxor` that clear it before each gather of attempt 4's loop were there so that no gather waits for an earlier one. Here the destination is the previous step's compare result, ready before the new positions are, so the zeroing buys nothing on the chain and costs four slots a step in the reorder buffer, which bounds how much of the next call overlaps.
- **check:** pass, 199,253 cases
- **compare:** no significant difference, 1.000x [0.999 – 1.001]; `k15` 1.00x at every size.
- **Kept:** no

## 8. The fourth step without a gather as well, by `vpermps`

- **Idea:** attempt 6 for one more step. The fourth probe is one of eight elements, by the outcomes of the first three. They are put in two vectors of four (the first step's outcome clear, and set), each in the order `2*m2 + m3`; `vpermps` picks the probe from each with indices built from the masks, `(m2 & 4) + (m3 & 2) + (0, 1)` in each 64-bit lane, and a blend by `m1` chooses. The two vectors and four halves do not fit the 128 bytes below the stack pointer, so the path moves `rsp` down by 232 bytes and back. Taken from n = 8; 4 to 7 keep attempt 6's three steps.
- **check:** pass, 199,918 cases (the first version failed with `SIGSEGV`: it stored the frame with aligned moves, and `rsp` is only 16-byte aligned)
- **compare:** no significant difference, 0.999x [0.995 – 1.002]; `k15` 1.00x overall: 1.03x from 16,384 to 262,144 elements, 0.93x to 0.95x at 16 and 64, level from 1,048,576.
- **Kept:** no
- **Notes:** the step saved is paid for in setting up: eight scalar loads and inserts for the candidates, six stores of the frame and their reloads, and two `vpermps` and a blend a vector, about as much as the gather they replace once the calls overlap.

## Where it stands

Eight attempts; 4 and 6 were kept after the first three. Final `judge run --record`, locked, on 8 December 2026 at a load average of 2.1 (the processor otherwise idle; the judge flagged the run as noisy for the load average). The report is `results/searchsorted_f64/x86_64-intel-r-core-tm-i5-14600kf.json`.

`random, scalars=k15`:

| n | kernel | naive C | speedup [95%] | NumPy | speedup [95%] |
|---|---|---|---|---|---|
| 16 | 15.4 ns | 47.8 ns | 3.11x [3.11 – 3.11] | 585.5 ns | 38.1x [38.03 – 38.12] |
| 64 | 25.5 ns | 64.6 ns | 2.53x [2.53 – 2.53] | 611.7 ns | 24.0x [23.93 – 24.00] |
| 256 | 35.9 ns | 77.3 ns | 2.15x [2.15 – 2.15] | 620.4 ns | 17.3x [17.27 – 17.28] |
| 1,024 | 48.8 ns | 95.1 ns | 1.95x [1.95 – 1.95] | 632.0 ns | 13.0x [12.95 – 12.96] |
| 4,096 | 62.8 ns | 115.2 ns | 1.83x [1.83 – 1.83] | 643.0 ns | 10.2x [10.24 – 10.25] |
| 16,384 | 82.0 ns | 144.7 ns | 1.76x [1.76 – 1.77] | 688.1 ns | 8.39x [8.39 – 8.40] |
| 65,536 | 105.3 ns | 184.8 ns | 1.75x [1.75 – 1.75] | 698.7 ns | 6.63x [6.63 – 6.64] |
| 262,144 | 133.4 ns | 231.4 ns | 1.73x [1.73 – 1.73] | 745.8 ns | 5.59x [5.59 – 5.59] |
| 1,048,576 | 191.2 ns | 258.5 ns | 1.35x [1.35 – 1.35] | 775.4 ns | 4.06x [4.05 – 4.06] |
| 4,194,304 | 245.3 ns | 314.5 ns | 1.28x [1.28 – 1.28] | 839.6 ns | 3.42x [3.42 – 3.42] |
| 16,777,216 | 318.5 ns | 386.6 ns | 1.21x [1.19 – 1.22] | 897.9 ns | 2.82x [2.77 – 2.83] |
| overall | | | 1.81x [1.81 – 1.81] | | 8.83x [8.82 – 8.83] |

The other two sets run the code they ran after attempt 3 (`compare` gave 1.00x at every size for both): 64 needles 3.55x [3.53 – 3.58] over the naive C and 6.41x [6.37 – 6.46] over NumPy; 1,000 needles 9.80x [9.75 – 9.87] and 9.73x [9.71 – 9.75]. All three: 3.98x [3.97 – 3.99] over the naive C, 8.20x [8.18 – 8.22] over NumPy. With 1,000 needles at 1,048,576 elements this run reads 14.3 us, 5.42x over NumPy, where attempt 3's read 12.6 us and `compare` 13.1 us for both versions: the spread between single runs at that size. With the output 16 bytes behind the needles, 1.03x overall: no stall.

What holds the few needles: the gather chain, about 26 cycles a step, now paid once for all of them, and from the fourth step on. With the same 15 needles on every call, the naive C's branches are learnt and it stays close: 1.21x to 1.35x over it from 1,048,576 elements, 1.73x to 1.83x from 4,096 to 262,144.

**What differs from the ARM64 kernel for a caller.**

- **Fewer than a group's worth of needles:** one to three are searched one at a time, with no padded group; four to sixteen are four vectors in registers, the last starting at `needles - 4`, so a count below sixteen searches some needles twice. Seventeen and more go through the chunks. The judge times 15 (`k15`), which takes the register path at every size.
- **Unsorted input:** the result is meaningless, as on ARM64, and the kernel stays inside its buffers by construction: `lo + len <= n` holds at every step for any data, and the gather-free first steps pick the same probes the steps would have made.
- **`out` is used as working storage** during the call when there are more than sixteen needles: an element holds the search's current position until its last step.

Left untried: the probe loop unrolled; a prefetch of both possible next probes; two vectors in place of four for four to eight needles, and a padded vector for one to three, which no timed set reaches, so `compare` could not see them; sending few needles against a large array to a branchy search, which would win the judge's rows from 1,048,576 because the needles repeat, and lose to fresh needles.

Found here and worth trying on ARM64: the first three steps of a few searches as compares with the seven elements their probes can be, picked by blends, in place of three dependent loads.
