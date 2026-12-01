# unique_counts_i64 attempts (x86-64)

There is no `kernel.s` beside this log: on x86-64 the kernel ships as its naive C. No assembly has been tried, and no x86-64 figure has been taken: the kernel was written on an Apple M1 Pro. The one attempt is the C itself.

## 1. The naive C: one int64 counter per value of the range

- **Idea:** clear `span` counters, then add one to `counts[x - lo]` for each element whose difference, as an unsigned number, is below `span`. `bincount_i64`'s x86-64 kernel is the model for assembly: the same counting with `lo` subtracted.
- **check:** not run on x86-64 here; `delivery check` in the Linux CI job compares the hooked `np.unique(x, return_counts=True)` and the other flagged calls with NumPy's
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** no figure.
