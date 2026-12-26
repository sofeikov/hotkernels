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
- **Kept:** yes, for correctness, although the exemption for a required change asks for "not significantly slower". No faster form that keeps to the selected elements was found, and the maintainer decides on the pull request.
- **Notes:** the blend stored 16 elements with 4 stores and this makes 16, so the loss is larger than on float64. The 1-minute load average was about 100, so these figures are to be read as ratios. What is left to try is in the sibling's log.
