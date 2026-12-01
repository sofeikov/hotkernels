# nanmax_rows_f64 attempts (x86-64)

There is no `kernel.s` beside this log: on x86-64 the kernel ships as its naive C. No assembly has been tried, and no x86-64 figure has been taken: the kernel was written on an Apple M1 Pro. The one attempt is the C itself.

## 1. The naive C: eight lanes per row, then the sign of a zero

- **Idea:** as on ARM64: every result but a zero has one bit pattern among the elements equal to it, so a row can be taken eight elements at a time, each lane keeping bottleneck's test, and the lanes combined by value; a zero result then takes the sign of the row's last zero, and a result of the starting infinity is kept only if the row holds a number.
- **check:** not run on x86-64 here; `delivery check` in the Linux CI job covers the hook
- **compare:** n/a (first version)
- **Kept:** yes
- **Notes:** no figure.
