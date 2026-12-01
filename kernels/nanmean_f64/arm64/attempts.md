# nanmean_f64 attempts (arm64)

All runs on an Apple M1 Pro (performance core), macOS, native. **Every judge command in this run takes `--unlocked`**: the kernel's `spec.py` and `naive.c` are new on this branch and not yet on `main`. `spec.py`, `naive.c` and `judge/` were not edited after the reference was committed. The machine was shared with other work throughout, at load averages of 50 to 95, so every figure here is indicative.

The design is `sum_f64`'s first version (its attempt 1): NumPy's tree walked with an explicit stack below `sp`, one leaf at a time. A NaN is masked away before it is added: `fcmeq` of a vector with itself, `and` with the mask. The masks, -1 as integers, are subtracted from four counters, which count the numbers. That is four instructions per register where `sum_f64` has one, sixteen per vector of eight elements: on this core's four vector pipes four cycles a vector, more than the three cycles of one addition's latency that make `sum_f64` run leaves side by side. So one leaf at a time is not held back by its chains of additions.

**Correctness beyond the judge.** Before the commit of `kernel.s`, `np.nanmean`, `np.nanvar` and `np.nanstd(ddof=1)` were compared with and without hotkernels on every n from 1 to 3,000 and 300 random n up to 3,000,000, at random element offsets, NaN shares of 0, 5, 50 and 95 percent, with negative zeros in a tenth of them: bits and types equal everywhere.

## 1. Baseline: the tree walked one leaf at a time, NaNs masked

- **Idea:** as above.
- **check:** pass
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** 1.79x the naive C overall (1.74x at 16, 1.70x at 4,096, 1.82x at 1,048,576: 729.7 ns and 193.8 us); NumPy from Python 16.8x at 4,096 and 4.32x at 1,048,576. Load average 86.
