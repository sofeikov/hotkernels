# searchsorted_right_f32 attempts (x86-64)

Siblings (see [Families](../../README.md#families)): `searchsorted_f32` (the other side). After a kept change, check whether it carries to each.

All runs on an Intel Core i5-14600KF (Raptor Lake, performance core, 48 KB first-level and 2 MB second-level cache per core, 24 MB third-level cache shared), Linux, locked, pinned to one performance core by the judge. The kernel was first written on an Apple M1 Pro ([its log](../arm64/attempts.md)). The x86-64 assembly is the left side's, `searchsorted_f32`, with the right side's compare; that kernel's log ([here](../../searchsorted_f32/x86_64/attempts.md)) has the attempts that shaped it.

## 1. The naive C: one search at a time

- **Idea:** `naive.c`, a binary search per needle with NumPy's ordering of floats, as the float64 kernel's reference.
- **check:** not run on x86-64 here; the C passes `judge check` on ARM64 (226,574 cases), and the Linux CI job runs `delivery check`, which calls it through the binding
- **compare:** n/a (first version)
- **Kept:** shipped until attempt 2
- **Notes:** no figure was taken then. Timed by attempt 2's `run`: with 64 needles 484 ns at 4,096 elements and 4.7 us at 16,777,216; with 1,000 needles 34 us at 1,024 and 372 us at 16,777,216.

## 2. The left side's kernel, with `<=` for `<`

- **Idea:** `searchsorted_f32` as it stands after its attempt 8 (eight searches to a `vgatherdps`, 32-bit positions in `out`, 128 searches in step and 1,024 beyond the second-level cache, the first three steps without a gather, the last step storing the 64-bit answers), with `vcmpleps` in place of `vcmpltps` and `cmovae` in place of `cmova`, and n as the answer of a NaN needle in place of the search for the first NaN of `a`. The same pair as `searchsorted_f64` and `searchsorted_right_f64`. `vgatherdps` is fast on this processor and slow on some others.
- **check:** pass (226,574 cases)
- **compare:** n/a (first assembly; `compare` needs a `kernel.s` at HEAD). `run`: 7.74x [7.72 – 7.78] over naive C overall (64 needles 4.81x, 1,000 needles 12.4x), 12.3x over NumPy.
- **Kept:** yes
- **Notes:** output 16 bytes behind its input: 1.07x overall, no size slower than 0.99x.

## Where it stands

Final `judge run`:

`random`:

| n | kernel | naive C | speedup [95%] | NumPy | speedup [95%] |
|---|---|---|---|---|---|
| 16 | 34.7 ns | 480.5 ns | 13.8x [13.75 – 13.95] | 1.3 us | 36.9x [36.38 – 37.99] |
| 64 | 52.3 ns | 1.0 us | 19.2x [19.12 – 19.38] | 1.9 us | 35.5x [35.30 – 35.64] |
| 256 | 68.5 ns | 353.5 ns | 5.16x [5.16 – 5.17] | 1.5 us | 21.4x [21.13 – 21.47] |
| 1,024 | 87.3 ns | 402.4 ns | 4.61x [4.61 – 4.61] | 1.0 us | 11.9x [11.90 – 11.91] |
| 4,096 | 106.4 ns | 484.4 ns | 4.55x [4.54 – 4.55] | 1.1 us | 10.4x [10.40 – 10.43] |
| 16,384 | 132.1 ns | 587.7 ns | 4.45x [4.44 – 4.46] | 1.2 us | 9.12x [9.11 – 9.14] |
| 65,536 | 190.4 ns | 778.2 ns | 4.09x [4.08 – 4.09] | 1.3 us | 6.99x [6.97 – 6.99] |
| 262,144 | 300.5 ns | 1.1 us | 3.68x [3.67 – 3.71] | 2.1 us | 7.13x [7.08 – 7.29] |
| 1,048,576 | 364.3 ns | 1.2 us | 3.40x [3.39 – 3.40] | 2.3 us | 6.35x [6.33 – 6.36] |
| 4,194,304 | 768.7 ns | 1.6 us | 2.04x [2.03 – 2.07] | 2.8 us | 3.70x [3.66 – 3.73] |
| 16,777,216 | 2.0 us | 4.7 us | 2.39x [2.38 – 2.40] | 4.9 us | 2.50x [2.49 – 2.51] |
| overall |  |  | 4.81x [4.81 – 4.82] |  | 9.93x [9.91 – 9.97] |

`random, scalars=many`:

| n | kernel | naive C | speedup [95%] | NumPy | speedup [95%] |
|---|---|---|---|---|---|
| 16 | 660.9 ns | 6.2 us | 9.33x [9.19 – 9.54] | 13.2 us | 20.0x [19.86 – 20.21] |
| 64 | 701.5 ns | 16.5 us | 23.5x [22.77 – 23.74] | 20.0 us | 28.5x [27.54 – 29.12] |
| 256 | 955.0 ns | 22.4 us | 23.5x [23.18 – 25.30] | 28.1 us | 29.4x [29.08 – 29.50] |
| 1,024 | 1.2 us | 34.1 us | 27.7x [27.61 – 27.72] | 36.3 us | 29.4x [29.39 – 29.49] |
| 4,096 | 1.5 us | 8.9 us | 6.07x [6.03 – 6.10] | 32.8 us | 22.3x [22.19 – 22.43] |
| 16,384 | 1.9 us | 19.4 us | 9.93x [9.66 – 10.29] | 45.1 us | 23.1x [23.01 – 23.27] |
| 65,536 | 3.3 us | 39.9 us | 12.2x [12.15 – 12.30] | 54.1 us | 16.6x [16.50 – 16.76] |
| 262,144 | 4.5 us | 51.0 us | 11.3x [11.18 – 11.38] | 66.4 us | 14.6x [14.58 – 14.75] |
| 1,048,576 | 8.4 us | 82.0 us | 9.74x [9.53 – 9.85] | 78.5 us | 9.32x [9.28 – 9.40] |
| 4,194,304 | 15.0 us | 157.2 us | 10.5x [10.28 – 11.00] | 88.2 us | 5.89x [5.81 – 5.94] |
| 16,777,216 | 40.9 us | 372.4 us | 9.11x [9.02 – 9.21] | 131.5 us | 3.22x [3.18 – 3.26] |
| overall |  |  | 12.4x [12.37 – 12.57] |  | 15.3x [15.27 – 15.37] |

Output 16 bytes behind its input:

| n | kernel | apart | speedup [95%] |
|---|---|---|---|
| 4,096 | 106.7 ns | 106.6 ns | 1.00x [1.00 – 1.00] |
| 16,384 | 132.2 ns | 132.3 ns | 1.00x [1.00 – 1.00] n.s. |
| 65,536 | 188.1 ns | 186.8 ns | 0.99x [0.99 – 0.99] |
| 262,144 | 249.7 ns | 253.3 ns | 1.01x [1.01 – 1.01] |
| 1,048,576 | 304.3 ns | 421.6 ns | 1.39x [1.37 – 1.40] |
| 4,194,304 | 646.2 ns | 675.5 ns | 1.05x [1.04 – 1.09] |
| 16,777,216 | 1.5 us | 1.7 us | 1.13x [1.11 – 1.15] |
| overall |  |  | 1.07x [1.07 – 1.08] |
