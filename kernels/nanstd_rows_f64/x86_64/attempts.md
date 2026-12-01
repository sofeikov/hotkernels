# nanstd_rows_f64 attempts (x86-64)

There is no `kernel.s` beside this log: on x86-64 the kernel ships as its naive C. No assembly has been tried, and no x86-64 figure has been taken: the kernel was written on an Apple M1 Pro. The one attempt is the C itself. The naive C rounds the square and the sum separately on x86-64 and fuses them on ARM64, to match bottleneck's builds for each ([docs/bottleneck-design.md](../../../docs/bottleneck-design.md#what-bottleneck-computes)). Whether the x86-64 bottleneck in use agrees is checked by `uv run judge check nanstd_rows_f64 --unlocked` in the Linux CI job and by the self-test of `install()`.

## 1. The naive C: eight rows at a time, a column at a time

- **Idea:** as on ARM64: bottleneck sums one row at a time, each addition waiting for the one before. Carry eight rows together, one accumulator each, and walk the columns in order: each row keeps bottleneck's order, so the result is the same bits, and the eight additions of a column are independent, so they overlap.
- **check:** not run on x86-64 here; `judge check nanstd_rows_f64 --unlocked` runs in the Linux CI job, and `delivery check` in the Linux CI job covers the hook
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** no figure.
