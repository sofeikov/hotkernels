# searchsorted_f32 attempts (x86-64)

Siblings (see [Families](../../README.md#families)): `searchsorted_right_f32` (the other side). After a kept change, check whether it carries to each.

All runs on an Intel Core i5-14600KF (Raptor Lake, performance core, 48 KB first-level and 2 MB second-level cache per core, 24 MB third-level cache shared), Linux, locked, pinned to one performance core by the judge. The kernel was first written on an Apple M1 Pro ([its log](../arm64/attempts.md)); the x86-64 assembly starts from this processor's `searchsorted_f64` ([its log](../../searchsorted_f64/x86_64/attempts.md)).

## 1. The naive C: one search at a time

- **Idea:** `naive.c`, a binary search per needle with NumPy's ordering of floats, as the float64 kernel's reference.
- **check:** not run on x86-64 here; the C passes `judge check` on ARM64 (226,574 cases), and the Linux CI job runs `delivery check`, which calls it through the binding
- **compare:** n/a (first version)
- **Kept:** shipped until attempt 2
- **Notes:** no figure was taken then. Timed by attempt 2's `run`: with 64 needles 490 ns at 4,096 elements and 3.0 us at 16,777,216; with 1,000 needles 33 us at 1,024 and 373 us at 16,777,216.

## 2. The float64 kernel's plan, eight searches to a `vgatherdps`, 32-bit positions

- **Idea:** the x86-64 `searchsorted_f64` with float32: up to 64 searches in step (512 from 524,288 elements, 2 MB), their positions kept in `out`. A float32 position fits 32 bits, so a vector holds eight searches and one `vgatherdps` makes eight probes, where the float64 kernel's `vgatherqpd` makes four: half the loads, compares, adds and stores per search. The positions of a chunk are packed into the first half of its part of `out` and widened to 64-bit answers in place when the chunk is done, from its end down, so that no store lands on a position not yet read (`vpmovzxdq`). Four to seven needles are one vector in registers, the first four and the last four; a count that is not a multiple of eight ends with one such vector over its last eight needles. An `a` of 2^31 elements or more, whose positions would not fit the gather's signed 32-bit indices, and fewer than four needles take one search at a time. `vgatherdps` is fast on this processor and slow on some others.
- **check:** pass (226,574 cases)
- **compare:** n/a (first assembly; `compare` needs a `kernel.s` at HEAD). `run`: 6.66x [6.61 – 6.69] over naive C overall (64 needles 4.04x, 1,000 needles 11.0x), 9.40x over NumPy.
- **Kept:** yes
- **Notes:** with 1,000 needles 1.6 us at 1,024 elements (20.7x) and 44.8 us at 16,777,216 (8.31x); with 64 needles 118 ns at 4,096 and 1.9 us at 16,777,216 (1.60x). Output 16 bytes behind its input: 0.99x overall, 0.84x at 4,096 (140 ns against 117 ns), 0.89x at 4,194,304, 1.18x at 1,048,576; the positions are stored where they were loaded, a step before, so the stall is small.

## 3. 128 searches in step while `a` fits the second-level cache

- **Idea:** with eight searches to a vector, a chunk of 64 needles has only eight gathers in flight per step, half what the float64 kernel has. 128 needles give sixteen.
- **check:** pass
- **compare:** significantly faster, 1.063x [1.059 – 1.066]
- **Kept:** yes
- **Notes:** only calls with more than 64 needles change. With 1,000: 1.14x to 1.28x from 16 to 16,384 elements, 1.08x at 262,144, nothing from 1,048,576 up, where the chunk is already 512.

## 4. 256 searches in step while `a` fits the second-level cache

- **Idea:** more gathers in flight again.
- **check:** pass
- **compare:** significantly slower, 0.994x [0.991 – 0.998]
- **Kept:** no
- **Notes:** 0.96x to 0.98x with 1,000 needles from 256 to 262,144 elements; 128 is where the gathers in flight stop paying for the longer walk over the positions.

## 5. 1,024 searches in step when `a` does not fit the second-level cache

- **Idea:** when the probes miss the caches, more searches in step are more misses in flight. 1,024 in place of 512.
- **check:** pass
- **compare:** significantly faster, 1.008x [1.007 – 1.009]
- **Kept:** yes
- **Notes:** with 1,000 needles (now one chunk) 1.04x at 1,048,576, 1.02x at 4,194,304, 1.10x at 16,777,216; nothing else changes.

## 6. The widening done by the last step

- **Idea:** the pass that widens a chunk's positions to 64-bit answers reads and writes the chunk once more. The last step goes from the top of the chunk down instead and stores the answers itself.
- **check:** pass
- **compare:** significantly faster, 1.008x [1.006 – 1.010]
- **Kept:** yes
- **Notes:** 1.02x to 1.03x with 1,000 needles at most sizes; 0.98x to 0.99x with 64 needles at 1,024 and 4,096 elements.

## 7. The second step without a gather

- **Idea:** after the first step every search's second probe is one of two elements, a[h2 - 1] or a[h1 + h2 - 1], both known before the sweep: one `vblendvps` by the first compare's mask picks it. The idea of the ARM64 kernel's first sweep.
- **check:** pass
- **compare:** significantly faster, 1.066x [1.060 – 1.072]
- **Kept:** yes
- **Notes:** largest where the searches are short: 1.20x at 16 elements with 64 needles, 1.08x at 4,096, 1.04x at 1,048,576; with 1,000 needles 1.15x at 16 and 1.02x at 1,048,576.

## 8. The third step without a gather

- **Idea:** the third probe is one of four elements, also known before the sweep: three `vblendvps` by the two masks before it pick it.
- **check:** pass
- **compare:** significantly faster, 1.030x [1.024 – 1.035]
- **Kept:** yes
- **Notes:** 1.04x with 64 needles from 1,024 to 1,048,576 elements and 1.09x at 16; 1.01x to 1.02x with 1,000 needles. A fourth step this way would take seven blends for one gather; not tried.

## Where it stands

Final `judge run`, 7.99x [7.96 – 8.04] over naive C and 11.3x over NumPy on the two timed tables together:

`random`:

| n | kernel | naive C | speedup [95%] | NumPy | speedup [95%] |
|---|---|---|---|---|---|
| 16 | 34.6 ns | 533.4 ns | 15.4x [15.08 – 15.61] | 1.3 us | 36.5x [36.43 – 36.59] |
| 64 | 52.9 ns | 1.1 us | 21.6x [21.52 – 21.67] | 1.8 us | 33.2x [32.96 – 33.50] |
| 256 | 69.9 ns | 342.0 ns | 4.89x [4.89 – 4.90] | 1.4 us | 19.8x [19.67 – 19.96] |
| 1,024 | 87.3 ns | 402.6 ns | 4.61x [4.61 – 4.61] | 982.4 ns | 11.3x [11.24 – 11.26] |
| 4,096 | 107.0 ns | 490.8 ns | 4.59x [4.57 – 4.59] | 1.0 us | 9.78x [9.76 – 9.80] |
| 16,384 | 132.3 ns | 602.0 ns | 4.55x [4.54 – 4.55] | 1.1 us | 8.68x [8.67 – 8.69] |
| 65,536 | 186.0 ns | 767.8 ns | 4.13x [4.12 – 4.13] | 1.3 us | 6.73x [6.72 – 6.74] |
| 262,144 | 252.8 ns | 999.7 ns | 3.95x [3.95 – 3.96] | 1.4 us | 5.48x [5.48 – 5.49] |
| 1,048,576 | 328.5 ns | 1.1 us | 3.49x [3.47 – 3.51] | 1.5 us | 4.58x [4.57 – 4.61] |
| 4,194,304 | 932.1 ns | 1.4 us | 1.51x [1.46 – 1.59] | 2.1 us | 2.25x [2.09 – 2.32] |
| 16,777,216 | 1.8 us | 3.2 us | 1.83x [1.79 – 1.88] | 3.4 us | 1.94x [1.91 – 1.99] |
| overall |  |  | 4.70x [4.68 – 4.73] |  | 8.51x [8.45 – 8.54] |

`random, scalars=many`:

| n | kernel | naive C | speedup [95%] | NumPy | speedup [95%] |
|---|---|---|---|---|---|
| 16 | 463.6 ns | 6.2 us | 13.3x [13.17 – 13.50] | 9.8 us | 21.1x [21.01 – 21.19] |
| 64 | 695.6 ns | 15.5 us | 22.2x [22.08 – 25.56] | 18.7 us | 26.9x [26.74 – 27.57] |
| 256 | 946.0 ns | 25.8 us | 27.3x [25.99 – 27.87] | 26.9 us | 28.5x [28.45 – 28.51] |
| 1,024 | 1.2 us | 33.4 us | 27.5x [27.44 – 27.59] | 35.3 us | 29.1x [29.03 – 29.12] |
| 4,096 | 1.4 us | 10.2 us | 7.07x [7.01 – 7.17] | 30.6 us | 21.3x [21.19 – 21.37] |
| 16,384 | 2.0 us | 19.9 us | 10.1x [9.77 – 10.38] | 42.5 us | 21.6x [21.53 – 21.66] |
| 65,536 | 3.3 us | 43.2 us | 13.3x [13.08 – 13.33] | 52.2 us | 16.1x [15.94 – 16.12] |
| 262,144 | 4.5 us | 54.8 us | 12.1x [11.94 – 12.32] | 64.3 us | 14.1x [14.10 – 14.31] |
| 1,048,576 | 8.1 us | 86.1 us | 10.6x [10.44 – 10.83] | 74.4 us | 9.18x [9.10 – 9.25] |
| 4,194,304 | 15.0 us | 174.7 us | 11.7x [11.28 – 11.81] | 86.5 us | 5.78x [5.74 – 5.83] |
| 16,777,216 | 40.6 us | 377.5 us | 9.30x [9.21 – 9.38] | 128.3 us | 3.16x [3.14 – 3.18] |
| overall |  |  | 13.6x [13.50 – 13.77] |  | 14.9x [14.91 – 14.97] |

Output 16 bytes behind its input:

| n | kernel | apart | speedup [95%] |
|---|---|---|---|
| 4,096 | 107.0 ns | 106.6 ns | 1.00x [1.00 – 1.00] |
| 16,384 | 133.2 ns | 131.9 ns | 0.99x [0.99 – 0.99] |
| 65,536 | 186.8 ns | 188.3 ns | 1.01x [1.01 – 1.01] |
| 262,144 | 258.0 ns | 249.7 ns | 0.97x [0.97 – 0.97] |
| 1,048,576 | 316.4 ns | 338.2 ns | 1.07x [1.07 – 1.07] |
| 4,194,304 | 719.7 ns | 616.6 ns | 0.86x [0.85 – 0.86] |
| 16,777,216 | 1.6 us | 1.6 us | 1.00x [0.98 – 1.01] n.s. |
| overall |  |  | 0.98x [0.98 – 0.98] |
