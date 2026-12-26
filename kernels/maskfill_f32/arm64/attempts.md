# maskfill_f32 attempts (arm64)

Siblings: `maskfill_f64`.

All runs on an Apple M1 Pro (macOS, ARM64), NumPy 2.5.5.

## 1. Baseline: adaptive port of `maskfill_f64` to 16-element (64-byte) blocks

- **Idea:** port `maskfill_f64/arm64/kernel.s` to 32-bit elements. `Lscan` skips all-zero 16-byte mask blocks without touching `x`. Sparse halves (`<= 1` or `<= 2` set bits) store `s0` directly using `(clz & ~7) >> 1`. Dense runs blend four `q` registers using `cmtst`, four `tbl`s, and four `bsl`s (rewriting unselected elements with their own bits, so the binding continues to hold the GIL on ARM64).
- **check:** pass (103,706 cases)
- **compare:** not run (first version; `naive.c` baseline). `run`: **6.38x [6.30 – 6.47] over naive C**, **31.7x [31.53 – 31.79] over NumPy**.
- **Kept:** yes
- **Notes:** `half_selected`: **13.0x [12.49 – 13.55]** over naive C (30.3x–37.6x from 65,536 to 16,777,216), 61.0x over NumPy. `few_selected`: 3.13x [3.09 – 3.17] over naive C (4.28x–5.16x from 262,144 up), 16.4x over NumPy. Machine load was 40.82 -> 40.07 during timing.

## 2. Write only the selected elements in the dense path

- **Idea:** required by [issue 674](https://github.com/sofeikov/hotkernels/issues/674), carried from `maskfill_f64` attempt 18, where it is described: one 4-byte store per element of a dense block, an unselected element's to the block's highest selected one. Attempt 1 wrote unselected elements back with their own bits, which undid writes that another process made to them.
- **check:** pass (103,706 cases)
- **compare:** significantly slower, 0.613x [0.609 – 0.617]. half_selected 0.41x (0.43x at 64, 0.30x from 1,024 to 16,384, 0.43x to 0.46x from 65,536 to 4,194,304, 0.55x at 16,777,216); few_selected 0.93x (0.70x at 16, 0.93x at 1,024, 0.98x to 0.99x from 4,096 up).
- **Kept:** no: replaced by attempt 3 before it was merged, for the reasons in the sibling's attempt 18.
- **Notes:** the blend stored 16 elements with 4 stores and this makes 16, so the loss is larger than on float64. The 1-minute load average was about 100, so these figures are to be read as ratios. What is left to try is in the sibling's log.

## 3. Store to each selected element once: list the positions, then store

- **Idea:** required by [issue 674](https://github.com/sofeikov/hotkernels/issues/674), carried from `maskfill_f64` attempt 19, where it is described. The two kernels are now the same but for the element's size.
- **check:** pass (103,706 cases)
- **compare:** against the blend on `main`: significantly slower, 0.640x [0.635 – 0.645]. half_selected 0.48x (attempt 2: 0.41x), few_selected 0.85x (attempt 2: 0.93x).
- **Kept:** yes, with attempt 4

## 4. At most eight selected of 64: take the positions from the bits, no list

- **Idea:** carried from `maskfill_f64` attempt 20.
- **check:** pass (103,706 cases)
- **compare:** against the blend on `main`: significantly slower, 0.741x [0.739 – 0.743]. half_selected 0.47x (0.55x at 16, 0.39x to 0.41x from 64 to 16,384, 0.50x to 0.54x from 65,536 to 4,194,304, 0.60x at 16,777,216); few_selected 1.16x (0.55x at 16, 1.20x at 64, 1.01x at 256, 1.30x at 4,096, 1.24x at 65,536, 1.50x at 1,048,576).
- **Kept:** yes, for correctness, although the exemption for a required change asks for "not significantly slower". The maintainer decides on the pull request.
- **Notes:** the blend stored 16 elements with 4 stores and this makes one for each selected element, so the loss on dense masks is larger than on float64. The 1-minute load average was about 120, so the figures are to be read as ratios.

## 5. Skip steps with nothing selected, and store whole vectors to steps selected throughout

- **Idea:** carried from `maskfill_f64` attempt 21, where it and the reason for it are described.
- **check:** pass (103,706 cases)
- **compare:** against the blend on `main`: significantly slower, 0.731x [0.725 – 0.737]. half_selected 0.48x (0.55x at 16, 0.40x to 0.42x from 64 to 4,096, 0.51x at 65,536, 0.52x at 1,048,576); few_selected 1.12x (0.55x at 16, 1.07x at 64, 0.99x at 256, 1.23x at 4,096, 1.17x at 65,536, 1.53x at 1,048,576).
- **Kept:** yes, although no timed distribution reaches either path; see the sibling's attempt 21. The maintainer decides on the pull request.
- **Notes:** from Python, `x[mask] = 0.0` against NumPy, this kernel and then `main`: nothing selected 5.9x and 2.7x at 4,096 elements, 2.9x and 1.7x at 1,048,576; everything selected 9.1x and 8.1x, 5.3x and 4.6x; runs of 300 6.1x and 7.1x, 3.8x and 4.0x. The load average was above 300, and about 720 for the comparison. Compared again at about 4: 0.723x [0.721 – 0.726], half_selected 0.46x (0.55x at 16, 0.42x at 64, 0.38x at 4,096, 0.51x at 1,048,576), few_selected 1.13x (0.55x at 16, 1.07x at 64, 1.22x at 4,096, 1.53x at 1,048,576). From Python again at 4 to 5, this kernel and then `main`: nothing selected 5.9x and 2.7x, 2.9x and 1.7x; everything selected 8.8x and 8.1x, 5.4x and 4.6x; runs of 300 6.2x and 6.9x, 3.8x and 4.0x.
