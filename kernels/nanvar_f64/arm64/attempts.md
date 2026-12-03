# nanvar_f64 attempts (arm64)

All runs on an Apple M1 Pro (performance core), macOS, native. **Every judge command in this run takes `--unlocked`**: the kernel's `spec.py` and `naive.c` are new on this branch and not yet on `main`. `spec.py`, `naive.c` and `judge/` were not edited after the reference was committed. The machine was shared with other work throughout, at load averages of 50 to 95, so every figure here is indicative.

The design is `nanmean_f64`'s, twice: NumPy's tree walked with an explicit stack below `sp`, one leaf at a time, first for the sum and count of the numbers (a NaN masked to +0.0 by `fcmeq` and `and`), then for the squared deviations from the mean (`fsub`, `fmul`, the mask): twenty instructions per vector of eight elements, five cycles on this core's four vector pipes. Without a degree of freedom the second walk is not made. See `kernels/nanmean_f64/arm64/attempts.md` for the differential test made with both kernels before the first commit.

## 1. Baseline: two walks of the tree, one leaf at a time, NaNs masked

- **Idea:** as above.
- **check:** pass
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** 2.07x the naive C overall (2.03x at 16, 2.06x at 4,096, 2.10x at 1,048,576: 1.6 us and 433.8 us); NumPy's `np.nanvar` from Python 15.3x at 4,096 and 5.23x at 1,048,576. Load average 93.

## 2. The second walk without masks when the mean is finite

- **Idea:** with a finite mean, `x - mean` is NaN exactly where `x` is, and so is its square; every other square is +0.0 or more. `fmaxnm` with +0.0 turns the NaN into +0.0 and leaves the rest, so `fsub`, `fmul`, `fmaxnm`, `fadd` are the whole term: sixteen instructions a vector where the masks took twenty. A mean that is not finite keeps the masked walk, whose NaNs and infinities fmaxnm would change.
- **check:** pass
- **compare:** significantly faster, 1.095x [1.095 – 1.096]
- **Kept:** yes
- **Notes:** 1.11x from 1,024 up (365.2 ns at 1,024, 389.2 us at 1,048,576), 1.03x to 1.08x below. Load average 48. `uv run judge run nanvar_f64 --unlocked` afterwards, at a load average of 88: 2.26x [2.25 – 2.27] over the naive C overall (2.16x at 16, 2.29x at 4,096, 2.34x at 1,048,576: 1.5 us and 390.0 us) and 30.1x over NumPy.
