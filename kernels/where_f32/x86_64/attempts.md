# where_f32 attempts (x86_64)

Attempt 1 was made on an Apple M1 Pro, with no x86-64 machine at hand. From attempt 2 every run is on an Intel Core i5-14600KF (Raptor Lake, performance core, 48 KB first-level and 2 MB second-level cache per core, 24 MB third-level cache shared), Linux, pinned to one performance core by the judge, locked against `main`. Other judges were running on other cores throughout (load average 5 to 11), so the sizes from 1,048,576 up are rough.

**Verdict: ships as assembly**, 2.20x [2.18 – 2.22] over the naive C and 15.0x over NumPy across both distributions in the recorded run.

Every element is 9 bytes read and 4 written. The naive C (`clang -O3 -march=x86-64-v3`) is 0.23 ns per element from 1,024 to 65,536; NumPy branches on every element, 2.6 ns per element at 65,536 with half the condition true and 0.58 with 95% true.

## 1. The naive C

- **Idea:** ship the reference, which clang compiles with the judge's flags for the x86-64-v3 level, until assembly is written and timed on this architecture. The `where_f64` kernel here ([its log](../../where_f64/x86_64/attempts.md)) is the place to start: the same select at the 4-byte width, one condition byte spread over each 32-bit lane (`vpmovzxbd` or a byte shuffle) and a blend, with that kernel's stores past the caches for large outputs.
- **check:** not run on x86-64. On ARM64 `uv run judge check where_f32 --unlocked` passes with the naive C alone
- **compare:** n/a: nothing to compare with, and no x86-64 machine to time it on
- **Kept:** superseded by attempt 2
- **Notes:** the binding's conditions are the same on both architectures, so on x86-64 `np.where` on float32 was served by this C until attempt 2.

## 2. `where_f64`'s kernel at the 4-byte width

- **Idea:** everything `where_f64` kept, with blocks of 32 elements in place of 16, so a block is still 128 bytes of each of a, b and out. Each half of the block's 32 condition bytes is loaded into both halves of a register (`vbroadcasti128`) and compared with zero; two `vpshufb` per half spread bytes 0 to 3 over the low half's four 32-bit lanes and 4 to 7 over the high half's (and 8 to 15 likewise), giving four lane masks, all ones where c is false. A group's output is (mask and b) or (a and not mask), loads folded in: no floating-point instruction touches the data. The leftover is one more block ending at the end of the buffers. Under 32 elements groups of eight with masks from `vpmovsxbd` and `vpcmpeqd`, the last ending at the end; 4 to 7 elements two groups of four; 1 to 3 a scalar loop with `cmovne`. From 40 elements a first group of eight is done where out is and the blocks start up to seven elements in, with out at a multiple of 32 bytes. Six `prefetcht0` per block, 512 bytes ahead, while those lines are inside the buffers. From 6,291,456 elements (24 MB of output, `where_f64`'s rule) `vmovntdq` stores, then `sfence`.
- **check:** pass, 47,204 cases. Outside the judge, a program calling the kernel on every n from 0 to 299 and at 6,291,455, 6,291,456 and 6,291,493 (the stores past the caches), with out at every byte offset 0 to 31 (4-byte steps above 1,000), condition bytes of any value from 0 to 255, and the bytes around out checked untouched: 9,624 runs, no failure.
- **compare:** n/a (`HEAD` has no `kernel.s`). `run`: 2.11x [2.09 – 2.13] over naive C overall (half_true 2.10x, mostly_true 2.12x), 14.9x over NumPy.
- **Kept:** yes
- **Notes:** 2.2x to 2.4x at 16 and 64, 2.7x at 256, 3.0x to 3.6x from 1,024 to 65,536 (0.07 ns per element), 1.15x at 262,144 (the third-level cache, where the kernel and the C are both at the speed of the lines), 1.07x to 1.11x at 1,048,576, 1.13x to 1.26x at 4,194,304 and 1.51x to 1.54x at 16,777,216, the one size with the stores past the caches.

## 3. Prefetch 1,024 bytes ahead

- **Idea:** a block of 32 elements covers the same 128 bytes as `where_f64`'s of 16, so 512 bytes is four blocks ahead in both; try eight.
- **check:** pass
- **compare:** no significant difference, 1.000x [0.994 – 1.005]
- **Kept:** no
- **Notes:** every size 0.99x to 1.02x.

## 4. Prefetch a and b only

- **Idea:** four prefetches per block in place of six: out is written whole, so its lines are only read for ownership.
- **check:** pass
- **compare:** significantly slower, 0.983x [0.978 – 0.987]
- **Kept:** no
- **Notes:** 0.96x to 0.97x at 16,384 and 65,536, where out's lines come from the second-level cache too.

## 5. All four groups of a block selected before any is stored

- **Idea:** the loads of a block ahead of its stores, as AGENTS.md advises for a kernel that reads one buffer and writes another of the same size: the four selects first, then the four stores.
- **check:** pass
- **compare:** no significant difference, 1.001x [0.998 – 1.003]
- **Kept:** no
- **Notes:** as in `where_f64` (its attempt 7).

## Where it stands

Recorded run, `uv run judge run where_f32 --record`, locked, at a load average of 10.4 (the judge warned of a noisy machine): 2.20x [2.18 – 2.22] over naive C over both distributions, 15.0x over NumPy.

`half_true`:

| n | kernel | naive C | speedup [95%] | NumPy | speedup [95%] |
|---|---|---|---|---|---|
| 16 | 1.9 ns | 4.7 ns | 2.43x [2.42 – 2.45] | 448.4 ns | 231x [230 – 232] |
| 64 | 7.9 ns | 22.7 ns | 2.87x [2.86 – 2.89] | 855.2 ns | 108x [108 – 109] |
| 256 | 23.5 ns | 75.7 ns | 3.21x [3.21 – 3.23] | 954.5 ns | 40.6x [40.42 – 40.66] |
| 1,024 | 73.8 ns | 278.5 ns | 3.77x [3.77 – 3.78] | 1.7 us | 22.4x [22.32 – 22.41] |
| 4,096 | 291.1 ns | 1.1 us | 3.74x [3.73 – 3.76] | 4.0 us | 13.6x [13.55 – 13.61] |
| 16,384 | 1.2 us | 4.4 us | 3.60x [3.58 – 3.61] | 40.7 us | 33.3x [33.15 – 33.57] |
| 65,536 | 4.9 us | 17.6 us | 3.59x [3.57 – 3.60] | 199.3 us | 40.6x [40.45 – 40.79] |
| 262,144 | 54.1 us | 70.7 us | 1.31x [1.29 – 1.32] | 816.7 us | 15.1x [14.91 – 15.26] |
| 1,048,576 | 548.4 us | 560.9 us | 1.02x [0.95 – 1.08] n.s. | 3.34 ms | 6.09x [5.63 – 6.50] |
| 4,194,304 | 3.00 ms | 3.55 ms | 1.18x [1.02 – 1.30] | 13.43 ms | 4.47x [3.65 – 5.01] |
| 16,777,216 | 6.85 ms | 10.29 ms | 1.50x [1.40 – 1.67] | 52.27 ms | 7.63x [7.12 – 8.05] |
| overall | | | 2.30x [2.27 – 2.34] | | 23.7x [23.17 – 23.99] |

`mostly_true`:

| n | kernel | naive C | speedup [95%] | NumPy | speedup [95%] |
|---|---|---|---|---|---|
| 16 | 2.0 ns | 4.7 ns | 2.40x [2.40 – 2.41] | 430.5 ns | 219x [219 – 220] |
| 64 | 7.6 ns | 16.2 ns | 2.13x [2.12 – 2.14] | 461.2 ns | 60.6x [60.45 – 60.72] |
| 256 | 22.0 ns | 61.2 ns | 2.79x [2.77 – 2.79] | 530.6 ns | 24.2x [24.12 – 24.23] |
| 1,024 | 70.5 ns | 233.0 ns | 3.31x [3.30 – 3.31] | 897.2 ns | 12.7x [12.72 – 12.76] |
| 4,096 | 268.8 ns | 924.1 ns | 3.44x [3.44 – 3.45] | 2.1 us | 7.92x [7.91 – 7.92] |
| 16,384 | 1.2 us | 3.7 us | 3.01x [2.99 – 3.02] | 7.2 us | 5.78x [5.76 – 5.80] |
| 65,536 | 4.6 us | 14.9 us | 3.24x [3.23 – 3.25] | 37.8 us | 8.20x [8.17 – 8.22] |
| 262,144 | 56.2 us | 63.9 us | 1.14x [1.14 – 1.14] | 173.4 us | 3.09x [3.08 – 3.09] |
| 1,048,576 | 246.6 us | 274.4 us | 1.11x [1.08 – 1.13] | 720.9 us | 2.92x [2.83 – 2.95] |
| 4,194,304 | 2.03 ms | 2.46 ms | 1.21x [1.17 – 1.24] | 3.29 ms | 1.62x [1.56 – 1.66] |
| 16,777,216 | 6.93 ms | 10.33 ms | 1.49x [1.46 – 1.55] | 18.44 ms | 2.66x [2.60 – 2.79] |
| overall | | | 2.11x [2.10 – 2.12] | | 9.54x [9.49 – 9.59] |

The two distributions take the same code; where they differ (16 to 256 and from 1,048,576 up in `half_true`, the naive C slower in that table) it is other work on the machine. 1,048,576 with half true took 548 us here and 281 us in attempt 2's run: in this run that size is noise.

The second table, output 16 bytes behind its input: 1.05x [1.04 – 1.06] of the clear placement overall. 0.96x at 4,096 (275.0 ns against 265.1) and 0.87x at 65,536 (5.6 us against 4.8), 1.03x to 1.10x at 16,384 and 262,144, level from 4,194,304 up; 1,048,576 at 1.50x is the clear placement's own slow timing. In attempt 2's run the same table was 1.07x overall, 0.91x at 16,384 and 1.04x at 65,536: a few percent either way that moves from size to size between runs, not a stall of the kind the processor's store forwarding gives.

What holds it:

- **16 to 65,536: the second-level cache.** 0.07 ns per element from 1,024 to 65,536, about 0.4 cycles: a block of 32 elements in about 12 cycles. The judge's pool of small inputs (4,096 elements in all, 53 KB for this kernel) does not fit the first-level cache beside everything else.
- **262,144: the third-level cache.** 0.21 ns per element, kernel and C both at the speed of the lines: 1.14x to 1.31x.
- **1,048,576 and 4,194,304: memory with ordinary stores.** 1.1x to 1.2x. `where_f64`'s attempt 9 (stores past the caches from where everything the call moves fills the third-level cache) was left to a person there and is not tried here for the same reason.
- **16,777,216: memory, stores past the caches.** 0.41 ns per element, 1.5x over the C.

What the kernel requires of its caller:

- out does not overlap c, a or b. Elements at the start and at the end of the arrays are selected and written twice, so every input must still hold its values after out has been written.
- A byte of c is true when it is not zero: checked outside the judge for every value 0 to 255 (attempt 2). The judge only sends 0 and 1.
- No buffer needs any alignment. An out that is not a multiple of 4 bytes is correct but is neither brought to a multiple of 32 nor stored past the caches.
- From 6,291,456 elements, with out at a multiple of 4 bytes, the output is in no cache when the kernel returns.

Instructions that are slow on some other x86-64 processors: none (`vpshufb`, `vbroadcasti128`, `vpmovsxbd`, `prefetcht0`, `vmovntdq`, `sfence`).

Not tried:

- **`vblendvps` for the select.** `where_f64`'s micro-benchmark found it no faster than the three logical instructions on this core, and it would read only the top bit of each lane.
- **Masked stores** (`vmaskmovps`), `where_f64`'s attempt 6: half a percent there, an instruction slow on older AMD processors, and not kept.
- **Stores past the caches from a lower size**: `where_f64`'s attempt 9, a rule left to a person.
